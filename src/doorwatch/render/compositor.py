"""Put picture, overlays and interface together, one output frame at a time, causally."""

import math
import statistics
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from doorwatch.config import RenderConfig
from doorwatch.i18n import Lang, fmt_seconds, ui
from doorwatch.io.manifest import ClipSource
from doorwatch.io.video import VideoWriter
from doorwatch.render import theme
from doorwatch.render.hud import Hud, HudState
from doorwatch.render.overlays import AlertInfo, VideoOverlay, Vignette
from doorwatch.schemas import FramePerception, FrameState, State, WindowDecision


@dataclass(frozen=True)
class FooterInfo:
    pose_model: str
    reasoner_model: str
    reasoner_local: bool
    pose_fps: float | None = None  # measured perception speed


@dataclass(frozen=True)
class ClipRenderInputs:
    clip: ClipSource
    src_width: int
    src_height: int
    src_fps: float
    n_src_frames: int
    perception: Sequence[FramePerception]  # indexed by source frame
    states: Sequence[FrameState]  # indexed by source frame
    decisions: Sequence[WindowDecision]
    tag: str
    footer: FooterInfo
    min_keypoint_conf: float
    hold_lost_frames: int


def source_index(j: int, fps: float, src_fps: float) -> int:
    """The source frame output frame `j` shows. Slower sources repeat frames."""
    return math.floor(j / fps * src_fps + 1e-6)


def footer_text(footer: FooterInfo, latency_s: float | None, lang: Lang) -> str:
    key = "footer_reasoner_local" if footer.reasoner_local else "footer_reasoner"
    if footer.pose_fps is None:
        pose = ui("footer_pose_plain", lang, model=footer.pose_model)
    else:
        pose = ui("footer_pose", lang, model=footer.pose_model, fps=round(footer.pose_fps))
    parts = [
        pose,
        ui(key, lang, model=footer.reasoner_model),
    ]
    if latency_s is not None:
        parts.append(ui("footer_latency", lang, seconds=fmt_seconds(latency_s, lang)))
    return " · ".join(parts)


class Compositor:
    """Stateful: call `compose` for output frames 0, 1, 2, ... in order."""

    def __init__(self, inputs: ClipRenderInputs, cfg: RenderConfig) -> None:
        self.inputs = inputs
        self.cfg = cfg
        self.hud = Hud(cfg)
        self.overlay = VideoOverlay(
            trail_s=cfg.trail_s,
            min_keypoint_conf=inputs.min_keypoint_conf,
            hold_lost_frames=inputs.hold_lost_frames,
            lang=cfg.lang,
            zone_fill_max_area=cfg.zone_fill_max_area,
        )
        self.debug: dict[str, object] = {}
        self._vignette = Vignette() if cfg.cctv_dressing and not inputs.clip.baked_overlay else None
        # Fit inside the video region: by width for 16:9 and wider, never cropped or stretched.
        region = theme.VIDEO
        self._scale = min(region.w / inputs.src_width, region.h / inputs.src_height)
        self._size = (
            min(region.w, round(inputs.src_width * self._scale)),
            min(region.h, round(inputs.src_height * self._scale)),
        )
        self._origin = ((region.w - self._size[0]) // 2, (region.h - self._size[1]) // 2)
        self._base: tuple[int, np.ndarray] | None = None
        self._alert: AlertInfo | None = None
        self._alert_frame = 0
        self._next = 0

    def _video_region(self, index: int, frame: np.ndarray) -> np.ndarray:
        if self._base is None or self._base[0] != index:
            shrinking = self._scale < 1
            picture = cv2.resize(
                frame,
                self._size,
                interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR,
            )
            if self._vignette is not None:
                picture = self._vignette(picture)
            region = np.empty((theme.VIDEO.h, theme.VIDEO.w, 3), np.uint8)
            region[:] = theme.PANEL
            (x, y), (w, h) = self._origin, self._size
            region[y : y + h, x : x + w] = picture
            self._base = (index, region)
        return self._base[1]

    def compose(self, j: int, frame: np.ndarray) -> np.ndarray:
        """Output frame `j`; `frame` is source frame `source_index(j, ...)`."""
        if j != self._next:
            raise ValueError(f"frames must be composed in order: expected {self._next}, got {j}")
        self._next += 1
        inputs, cfg = self.inputs, self.cfg
        index = source_index(j, cfg.fps, inputs.src_fps)
        t = j / cfg.fps
        state = inputs.states[index]
        # A candidate still being confirmed reads as analysing. Display only.
        candidate = state.state is State.IDLE and bool(inputs.perception[index].provisional)
        analysing = state.analysing or candidate

        if self._alert is None and state.state is State.ALERT:
            since = state.alert_since_t if state.alert_since_t is not None else state.t
            self._alert = AlertInfo(since, state.first_person_t, cfg.lang)
            self._alert_frame = j
        flash = 1.0
        if self._alert is not None and cfg.alert_flash_frames:
            flash = min(1.0, (j - self._alert_frame) / cfg.alert_flash_frames)

        region = self.overlay.draw(
            self._video_region(index, frame),
            inputs.perception[index].persons,
            state=state.state,
            analysing=analysing,
            t=index / inputs.src_fps,
            scale=self._scale,
            zones=inputs.clip.zones,
            active_cues=state.active_cues,
            alert=self._alert,
            flash_progress=flash,
            origin=self._origin,
            provisional=inputs.perception[index].provisional,
        )

        latencies = [
            d.latency_s for d in inputs.decisions if d.attempts > 0 and d.visible_from_t <= t
        ]
        median = statistics.median(latencies) if latencies else None
        canvas = np.empty((theme.CANVAS_H, theme.CANVAS_W, 3), np.uint8)
        self.hud.draw(
            canvas,
            HudState(
                t=t,
                duration_s=inputs.n_src_frames / inputs.src_fps,
                state=state.state,
                analysing=analysing,
                # "no one in view" must not stand under the analysing chip
                activity=None if candidate else state.activity,
                confidence=None if candidate else state.confidence,
                risk_score=state.risk_score,
                active_cues=tuple(state.active_cues),
                tag=inputs.tag,
                show_camera=not inputs.clip.baked_overlay,
                footer=footer_text(inputs.footer, median, cfg.lang),
                alert_since_t=None if self._alert is None else self._alert.alert_since_t,
            ),
        )
        canvas[theme.VIDEO.y0 : theme.VIDEO.y1] = region
        self.debug = {
            **self.hud.debug,
            "skeleton": theme.state_color(state.state, analysing),
            "banner": None if self._alert is None else self._alert.banner_text,
            "vignette": self._vignette is not None,
            "source_index": index,
        }
        return canvas


def output_frame_count(inputs: ClipRenderInputs, fps: float, end_s: float | None = None) -> int:
    count = math.ceil((inputs.n_src_frames - 1e-6) / inputs.src_fps * fps)
    while count > 0 and source_index(count - 1, fps, inputs.src_fps) >= inputs.n_src_frames:
        count -= 1
    if end_s is not None:
        count = min(count, max(0, math.ceil(end_s * fps - 1e-6)))
    return count


def iter_composited(
    inputs: ClipRenderInputs,
    frames: Iterable[np.ndarray],
    cfg: RenderConfig,
    *,
    end_s: float | None = None,
) -> Iterator[np.ndarray]:
    """Output frames at `cfg.fps`, reading `frames` lazily, one source frame at a time."""
    compositor = Compositor(inputs, cfg)
    source = iter(frames)
    held: np.ndarray | None = None
    held_index = -1
    for j in range(output_frame_count(inputs, cfg.fps, end_s)):
        wanted = source_index(j, cfg.fps, inputs.src_fps)
        while held_index < wanted:
            held = next(source, None)
            if held is None:
                raise ValueError(f"frames ended at {held_index + 1}, needed frame {wanted}")
            held_index += 1
        assert held is not None
        yield compositor.compose(j, held)


def render_clip(
    inputs: ClipRenderInputs,
    frames: Iterable[np.ndarray],
    cfg: RenderConfig,
    out_path: Path,
    *,
    end_s: float | None = None,
) -> Path:
    with VideoWriter(out_path, theme.CANVAS_W, theme.CANVAS_H, cfg.fps, crf=cfg.crf) as writer:
        for frame in iter_composited(inputs, frames, cfg, end_s=end_s):
            writer.write(frame)
    return Path(out_path)
