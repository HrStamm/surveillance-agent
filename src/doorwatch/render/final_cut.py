"""Stage 6 (spec 9.5): the storyboard's clips and the end card, as one video.

Every number on the end card is counted from the segments that are shown. The one fact about a
human's expectation that it needs comes from `eval.json`, never from the manifest.
"""

import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import yaml
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from doorwatch import paths
from doorwatch.config import Config
from doorwatch.fusion.state_machine import max_state
from doorwatch.i18n import count_text
from doorwatch.io import cache, video
from doorwatch.io.manifest import ClipSource
from doorwatch.render import stage, theme
from doorwatch.render.compositor import (
    ClipRenderInputs,
    iter_composited,
    output_frame_count,
    source_index,
)
from doorwatch.render.overlays import count_skeletons
from doorwatch.render.text import SANS, blit_text, fit_font
from doorwatch.schemas import State

log = logging.getLogger(__name__)

_MIN_DURATION_S, _MAX_DURATION_S = 12.0, 20.0
_INTRO_S = 2.0
_INTRO_H = 64
_STILL_SIZE = (540, 675)
_STILL_QUALITY = 85
_CARD_FIRST_PX, _CARD_FIRST_MIN_PX, _CARD_FIRST_H = 64, 24, 120
_CARD_PX, _CARD_MIN_PX, _CARD_H = 34, 18, 64


class FinalCutError(Exception):
    """The final cut cannot be made honestly from what is there."""


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Segment(_Model):
    clip_id: str | None
    end_s: Annotated[float, Field(gt=0)]
    tag: str


class EndCardLine(_Model):
    text: str
    when: Literal["always", "local_device", "staged"]


class EndCard(_Model):
    duration_s: Annotated[float, Field(gt=0)]
    lines: list[EndCardLine]


class FinalCutConfig(_Model):
    output: str
    poster: str
    fps: Annotated[int, Field(gt=0)]
    intro_text: str | None
    transition_frames: Annotated[int, Field(ge=0)]
    poster_after_alert_s: Annotated[float, Field(ge=0)]
    segments: Annotated[list[Segment], Field(min_length=1)]
    end_card: EndCard


class SegmentSummary(_Model):
    clip_id: str
    tag: str
    end_s: float
    n_frames: int
    max_state_shown: State
    max_state_whole_clip: State
    alert_t_shown: float | None
    state_settled: bool
    outcome: str
    expected_max_state: State
    page: str | None
    licence: str
    licence_checked: date | None


class FinalSummary(_Model):
    segments: list[SegmentSummary]
    end_card_lines: list[str]
    clips: int
    alerts: int
    false_alarms: int
    matches_eval: bool
    duration_s: float
    n_frames: int
    video: stage.VideoCheck
    first_frame_persons: int
    first_frame_provisional: int
    output: Path
    poster: Path
    stills: list[Path]
    warnings: list[str]


@dataclass(frozen=True)
class _Part:
    """One segment, checked and ready to be composited."""

    clip: ClipSource
    segment: Segment
    inputs: ClipRenderInputs
    evaluated: dict[str, str]  # the clip's row of eval.json
    n_frames: int


def load_final_cut(path: Path | None = None) -> FinalCutConfig:
    path = path or paths.final_cut_config_path()
    try:
        return FinalCutConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except (OSError, yaml.YAMLError, ValidationError) as exc:
        raise FinalCutError(f"could not load {path}: {exc}") from exc


def _evaluated_clips() -> dict[str, dict]:
    """The default row of `eval.json`, by clip id."""
    path = paths.eval_json_path()
    if not path.is_file():
        raise FinalCutError(f"no {path}: run `doorwatch eval` first")
    report = json.loads(path.read_text(encoding="utf-8"))
    row = next((r for r in report["rows"] if r["row_id"] == report["default_row"]), None)
    if row is None:
        raise FinalCutError(f"{path} has no default row: run `doorwatch eval` again")
    return {clip["clip_id"]: clip for clip in row["clips"]}


def _check(cfg: Config, fc: FinalCutConfig, sources: Mapping[str, ClipSource]) -> list[_Part]:
    chosen: list[tuple[Segment, ClipSource]] = []
    for n, segment in enumerate(fc.segments, start=1):
        if segment.clip_id is None:
            raise FinalCutError(f"segment {n} has no clip_id: choose a clip in the storyboard")
        clip = sources.get(segment.clip_id)
        if clip is None:
            raise FinalCutError(f"segment {n}: unknown clip id {segment.clip_id}")
        if not clip.publish_ok:
            raise FinalCutError(f"{clip.id} is not publish_ok and may not appear in the video")
        chosen.append((segment, clip))
    if fc.fps != cfg.render.fps:
        raise FinalCutError(f"storyboard fps {fc.fps} differs from render.fps {cfg.render.fps}")

    inputs: list[ClipRenderInputs] = []
    for segment, clip in chosen:
        try:
            inputs.append(stage.build_inputs(clip, cfg, tag=segment.tag))
        except (stage.StaleUpstreamError, FileNotFoundError) as exc:
            raise FinalCutError(str(exc)) from exc

    evaluated = _evaluated_clips()
    parts: list[_Part] = []
    for (segment, clip), clip_inputs in zip(chosen, inputs, strict=True):
        entry = evaluated.get(clip.id)
        if entry is None or entry["outcome"] == "not_run":
            raise FinalCutError(f"eval.json has no result for {clip.id}: run `doorwatch eval`")
        n_frames = output_frame_count(clip_inputs, fc.fps, segment.end_s)
        parts.append(_Part(clip, segment, clip_inputs, entry, n_frames))
    return parts


def _shown_states(part: _Part, fps: int) -> list[State]:
    src_fps = part.inputs.src_fps
    return [part.inputs.states[source_index(j, fps, src_fps)].state for j in range(part.n_frames)]


def _summarise(part: _Part, fps: int) -> SegmentSummary:
    shown = _shown_states(part, fps)
    last = source_index(part.n_frames - 1, fps, part.inputs.src_fps)
    seen = part.inputs.states[: last + 1]
    alert_t = next((s.alert_since_t for s in seen if s.state is State.ALERT), None)
    final_second = range(max(1, part.n_frames - fps), part.n_frames)
    return SegmentSummary(
        clip_id=part.clip.id,
        tag=part.segment.tag,
        end_s=part.segment.end_s,
        n_frames=part.n_frames,
        max_state_shown=max_state(seen),
        max_state_whole_clip=max_state(part.inputs.states),
        alert_t_shown=alert_t,
        state_settled=all(shown[j] == shown[j - 1] for j in final_second),
        outcome=part.evaluated["outcome"],
        expected_max_state=part.evaluated["expected_max_state"],
        page=part.clip.page,
        licence=part.clip.licence,
        licence_checked=part.clip.licence_checked,
    )


def _end_card_lines(
    cfg: Config, fc: FinalCutConfig, parts: list[_Part], counts: Mapping[str, int]
) -> list[str]:
    device = cfg.render.device_label
    allowed = {
        "always": True,
        "local_device": bool(device) and all(p.inputs.footer.reasoner_local for p in parts),
        "staged": any(p.clip.staged for p in parts),
    }
    values = {key: count_text(key, n, cfg.render.lang) for key, n in counts.items()}
    return [
        line.text.format(**values, device_label=device)
        for line in fc.end_card.lines
        if allowed[line.when]
    ]


def end_card(lines: list[str]) -> np.ndarray:
    """The lines as one block in the middle of the canvas, the first one large."""
    canvas = np.empty((theme.CANVAS_H, theme.CANVAS_W, 3), np.uint8)
    canvas[:] = theme.BACKGROUND
    if not lines:
        return canvas
    height = _CARD_FIRST_H + _CARD_H * (len(lines) - 1)
    y = (theme.CANVAS_H - height) / 2
    for i, line in enumerate(lines):
        if i == 0:
            font = fit_font(
                line, SANS, "SemiBold", _CARD_FIRST_PX, _CARD_FIRST_MIN_PX, theme.INNER_W
            )
            color, advance = theme.TEXT, _CARD_FIRST_H
        else:
            font = fit_font(line, SANS, "Regular", _CARD_PX, _CARD_MIN_PX, theme.INNER_W)
            color, advance = theme.TEXT_DIM, _CARD_H
        blit_text(canvas, (theme.CANVAS_W / 2, y + advance / 2), line, font, color, "mm")
        y += advance
    return canvas


def _caption(frame: np.ndarray, text: str) -> np.ndarray:
    """A strip with `text` along the bottom of the video region."""
    out = frame.copy()
    top = theme.VIDEO.y1 - _INTRO_H
    strip = out[top : theme.VIDEO.y1]
    strip[:] = (strip * 0.25 + np.array(theme.BACKGROUND) * 0.75).astype(np.uint8)
    font = fit_font(text, SANS, "SemiBold", 34, 18, theme.INNER_W)
    blit_text(out, (theme.CANVAS_W / 2, top + _INTRO_H / 2), text, font, theme.TEXT, "mm")
    return out


def _fade(outgoing: np.ndarray, incoming: np.ndarray, share: float) -> np.ndarray:
    mixed = outgoing * (1 - share) + incoming * share
    return np.round(mixed).astype(np.uint8)


def _poster_position(parts: list[_Part], fc: FinalCutConfig) -> tuple[int, int, bool]:
    """(segment, frame within it) of the poster, and whether an alert was found."""
    for i, part in enumerate(parts):
        shown = _shown_states(part, fc.fps)
        if State.ALERT in shown:
            after = round(fc.poster_after_alert_s * fc.fps)
            return i, min(part.n_frames - 1, shown.index(State.ALERT) + after), True
    return 0, parts[0].n_frames // 2, False


def _save_stills(directory: Path, stills: Mapping[str, np.ndarray]) -> list[Path]:
    paths.ensure_dir(directory)
    written = []
    for name, frame in stills.items():
        path = directory / f"{name}.jpg"
        image = Image.fromarray(frame).resize(_STILL_SIZE, Image.Resampling.LANCZOS)
        image.save(path, quality=_STILL_QUALITY)
        written.append(path)
    return written


def _warnings(segments: list[SegmentSummary], duration_s: float, has_alert: bool) -> list[str]:
    found: list[str] = []
    if not _MIN_DURATION_S <= duration_s <= _MAX_DURATION_S:
        found.append(
            f"duration {duration_s:.1f} s is outside {_MIN_DURATION_S:g} to {_MAX_DURATION_S:g} s"
        )
    for s in segments:
        if not s.state_settled:
            found.append(f"{s.clip_id}: the state had not settled at {s.end_s:g} s")
        if s.max_state_whole_clip != s.max_state_shown:
            found.append(
                f"{s.clip_id}: {s.max_state_whole_clip.value} is reached only after the cut "
                f"at {s.end_s:g} s"
            )
    if not has_alert:
        found.append("no shown segment reaches ALERT: the poster is from the first segment")
    return found


def build_final(
    cfg: Config,
    fc: FinalCutConfig,
    sources: Mapping[str, ClipSource],
    *,
    stills_dir: Path | None = None,
) -> FinalSummary:
    """Check everything first, then write the video, the poster and `final.json`."""
    parts = _check(cfg, fc, sources)
    segments = [_summarise(part, fc.fps) for part in parts]
    alerted = [s for s in segments if s.max_state_shown is State.ALERT]
    counts = {
        "clips": len(segments),
        "alerts": len(alerted),
        "false_alarms": sum(s.expected_max_state is State.NORMAL for s in alerted),
    }
    lines = _end_card_lines(cfg, fc, parts, counts)
    card = end_card(lines)
    card_frames = round(fc.end_card.duration_s * fc.fps)
    poster_part, poster_at, has_alert = _poster_position(parts, fc)

    output, poster_path = paths.resolve(fc.output), paths.resolve(fc.poster)
    kept: dict[str, np.ndarray] = {}
    previous: np.ndarray | None = None  # the frozen last frame of the outgoing part
    total = 0
    with video.VideoWriter(
        output, theme.CANVAS_W, theme.CANVAS_H, fc.fps, crf=cfg.render.crf
    ) as writer:

        def emit(frame: np.ndarray, k: int) -> None:
            """Frame `k` of the current part, cross-faded from the previous part at its start."""
            nonlocal total
            if previous is not None and k < fc.transition_frames:
                frame = _fade(previous, frame, (k + 1) / (fc.transition_frames + 1))
            if fc.intro_text is not None and total < _INTRO_S * fc.fps:
                frame = _caption(frame, fc.intro_text)
            writer.write(frame)
            total += 1

        for i, part in enumerate(parts):
            source = video.iter_frames(paths.source_video_path(part.clip.id))
            composited = iter_composited(part.inputs, source, cfg.render, end_s=part.segment.end_s)
            last: np.ndarray | None = None
            for k, frame in enumerate(composited):
                if (i, k) == (poster_part, poster_at):
                    kept["still_alert"] = frame
                if (i, k) == (len(parts) - 1, part.n_frames // 2):
                    kept["still_calm"] = frame
                emit(frame, k)
                last = frame
            previous = last
        for k in range(card_frames):
            emit(card, k)

    paths.ensure_dir(poster_path.parent)
    Image.fromarray(kept["still_alert"]).save(poster_path, format="PNG")
    stills = []
    if stills_dir is not None:
        stills = _save_stills(stills_dir, {**kept, "still_endcard": card})

    first = parts[0].inputs
    persons, provisional = count_skeletons(
        first.perception[0].persons,
        first.perception[0].provisional,
        first.min_keypoint_conf,
        first.hold_lost_frames,
    )
    duration_s = total / fc.fps
    summary = FinalSummary(
        segments=segments,
        end_card_lines=lines,
        **counts,
        matches_eval=all(
            s.max_state_shown == p.evaluated.get("reached_max_state")
            for s, p in zip(segments, parts, strict=True)
        ),
        duration_s=duration_s,
        n_frames=total,
        video=stage.verify_video(output),
        first_frame_persons=persons,
        first_frame_provisional=provisional,
        output=output,
        poster=poster_path,
        stills=stills,
        warnings=_warnings(segments, duration_s, has_alert),
    )
    for warning in summary.warnings:
        log.debug("final cut: %s", warning)
    cache.write_json(paths.final_json_path(), summary)
    return summary
