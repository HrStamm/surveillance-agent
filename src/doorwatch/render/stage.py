"""Stage 5 (spec 8 and 9): cached states in, the annotated video out. No model is ever run."""

import logging
import math
from pathlib import Path

from PIL import Image, ImageDraw
from pydantic import BaseModel, ConfigDict

from doorwatch import paths
from doorwatch.config import Config, config_hash
from doorwatch.cues.stage import StaleUpstreamError
from doorwatch.fusion import stage as fusion_stage
from doorwatch.io import cache, video
from doorwatch.io.ingest import load_ingest
from doorwatch.io.manifest import ClipSource
from doorwatch.perception.stage import load_perception, load_summary
from doorwatch.reasoning import stage as reasoning_stage
from doorwatch.render import theme
from doorwatch.render.compositor import (
    ClipRenderInputs,
    FooterInfo,
    output_frame_count,
    render_clip,
    source_index,
)
from doorwatch.render.text import MONO, draw_text, fit_font
from doorwatch.schemas import FrameState, Stage

log = logging.getLogger(__name__)

__all__ = [
    "RenderSummary",
    "ReviewFrames",
    "StaleUpstreamError",
    "VideoCheck",
    "run_render",
    "verify_video",
    "write_review_frames",
]

_LOCAL_BACKENDS = ("ollama", "rules")
# Part of the render config hash: bump it when the drawing changes, so cached videos rerun.
_RENDERER_VERSION = "review-2"
_EXPECTED_FPS = 30.0
_TILE_W = 360
_TILE_H = _TILE_W * theme.CANVAS_H // theme.CANVAS_W
_CAPTION_H = 30
_PER_ROW = 5
_NEIGHBOURS = 2


class RenderSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    clip_id: str
    variant: str | None
    n_frames: int
    seconds: float
    fps: int
    path: Path
    cached: bool = False


class VideoCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: Path
    width: int
    height: int
    codec: str
    pix_fmt: str
    fps: float
    has_audio: bool
    ok: bool

    def describe(self) -> str:
        audio = " audio" if self.has_audio else ""
        return (
            f"{self.width}x{self.height} {self.codec} {self.pix_fmt} {self.fps:g}fps{audio} "
            f"{'ok' if self.ok else 'FAIL'}"
        )


class ReviewFrames(BaseModel):
    model_config = ConfigDict(extra="forbid")

    frames: list[Path]
    sheet: Path
    small: Path


def _config_hash(clip: ClipSource, cfg: Config, tag: str) -> str:
    drawn = {
        "baked_overlay": clip.baked_overlay,
        "zones": clip.zones.model_dump(mode="json"),
        "tag": tag,
        "renderer": _RENDERER_VERSION,
    }
    return cache.combine_hash(config_hash(cfg, Stage.RENDER), cache.hash_obj(drawn))


def _footer(clip_id: str, variant: str | None) -> FooterInfo:
    perception = cache.read_meta(clip_id, Stage.PERCEPTION)
    reasoner = cache.read_meta(clip_id, Stage.REASONER, variant)
    assert perception is not None and reasoner is not None  # the states were found fresh
    return FooterInfo(
        pose_model=perception.extra["model_id"],
        reasoner_model=reasoner.extra["model"],
        reasoner_local=reasoner.extra["backend"] in _LOCAL_BACKENDS,
        pose_fps=load_summary(clip_id).infer_fps,
    )


def require_states(clip: ClipSource, cfg: Config, *, variant: str | None = None) -> None:
    """Raise `StaleUpstreamError` unless the cached states are current."""
    if not fusion_stage.is_fresh(clip, cfg, variant=variant):
        flag = f" --variant {variant}" if variant else ""
        raise StaleUpstreamError(
            f"{clip.id}: fusion output is missing or stale: "
            f"run `doorwatch fuse --clip {clip.id}{flag}` first"
        )


def build_inputs(
    clip: ClipSource, cfg: Config, *, variant: str | None = None, tag: str
) -> ClipRenderInputs:
    """Everything the compositor needs, read from current caches only."""
    require_states(clip, cfg, variant=variant)
    record = load_ingest(clip.id)
    return ClipRenderInputs(
        clip=clip,
        src_width=record.video.width,
        src_height=record.video.height,
        src_fps=record.video.fps,
        n_src_frames=record.video.n_frames,
        perception=load_perception(clip.id),
        states=fusion_stage.load_states(clip.id, variant),
        decisions=reasoning_stage.load_decisions(clip.id, variant),
        tag=tag,
        footer=_footer(clip.id, variant),
        min_keypoint_conf=cfg.perception.min_keypoint_conf,
        hold_lost_frames=cfg.perception.hold_lost_frames,
    )


def run_render(
    clip: ClipSource,
    cfg: Config,
    *,
    variant: str | None = None,
    tag: str | None = None,
    force: bool = False,
) -> RenderSummary:
    """Never runs an earlier stage: stale or missing states raise `StaleUpstreamError`."""
    require_states(clip, cfg, variant=variant)
    tag = clip.id if tag is None else tag
    out_path = paths.render_path(clip.id, variant)
    wanted = _config_hash(clip, cfg, tag)
    upstream = cache.upstream_hash(clip.id, Stage.FUSION, variant)
    if not force and cache.is_fresh(
        clip.id, Stage.RENDER, wanted, upstream, variant=variant, outputs=[out_path]
    ):
        meta = cache.read_meta(clip.id, Stage.RENDER, variant)
        assert meta is not None
        log.debug("%s: render is cached", clip.id)
        return RenderSummary.model_validate({**meta.extra, "cached": True})

    inputs = build_inputs(clip, cfg, variant=variant, tag=tag)
    # An interrupted run must not leave old hashes vouching for a new file.
    paths.stage_meta_path(clip.id, Stage.RENDER, variant).unlink(missing_ok=True)
    render_clip(inputs, video.iter_frames(paths.source_video_path(clip.id)), cfg.render, out_path)
    n_frames = output_frame_count(inputs, cfg.render.fps)
    summary = RenderSummary(
        clip_id=clip.id,
        variant=variant,
        n_frames=n_frames,
        seconds=n_frames / cfg.render.fps,
        fps=cfg.render.fps,
        path=out_path,
    )
    cache.write_meta(
        clip.id,
        Stage.RENDER,
        wanted,
        upstream,
        variant=variant,
        extra=summary.model_dump(mode="json", exclude={"cached"}),
    )
    return summary


def verify_video(path: str | Path) -> VideoCheck:
    """Is this a file that can be posted: canvas size, H.264 yuv420p at 30 fps, silent."""
    info = video.probe(path)
    ok = (
        (info.width, info.height) == (theme.CANVAS_W, theme.CANVAS_H)
        and info.codec == "h264"
        and info.pix_fmt == "yuv420p"
        and math.isclose(info.fps, _EXPECTED_FPS, abs_tol=0.01)
        and not info.has_audio
    )
    return VideoCheck(
        path=Path(path),
        width=info.width,
        height=info.height,
        codec=info.codec,
        pix_fmt=info.pix_fmt,
        fps=info.fps,
        has_audio=info.has_audio,
        ok=ok,
    )


def _state_changes(
    states: list[FrameState], n_frames: int, fps: float, src_fps: float
) -> list[tuple[int, str]]:
    """(first output frame of the new state, "OLD_NEW") for every change."""
    shown = [states[source_index(j, fps, src_fps)].state for j in range(n_frames)]
    return [
        (j, f"{shown[j - 1].value}_{shown[j].value}")
        for j in range(1, n_frames)
        if shown[j] != shown[j - 1]
    ]


def _write_sheet(path: Path, tiles: list[tuple[str, Image.Image]]) -> None:
    columns = min(_PER_ROW, len(tiles))
    rows = math.ceil(len(tiles) / _PER_ROW)
    cell_h = _TILE_H + _CAPTION_H
    sheet = Image.new("RGB", (columns * _TILE_W, rows * cell_h), theme.PANEL)
    draw = ImageDraw.Draw(sheet)
    for i, (name, tile) in enumerate(tiles):
        x, y = (i % _PER_ROW) * _TILE_W, (i // _PER_ROW) * cell_h
        sheet.paste(tile, (x, y + _CAPTION_H))
        font = fit_font(name, MONO, "Regular", 18, 10, _TILE_W - 16)
        draw_text(sheet, (x + 8, y + _CAPTION_H // 2), name, font, theme.TEXT, anchor="lm")
        draw.rectangle((x, y, x + _TILE_W - 1, y + cell_h - 1), outline=theme.TEXT_DIM)
    sheet.save(path, quality=92)


def write_review_frames(
    clip: ClipSource, cfg: Config, *, variant: str | None = None
) -> ReviewFrames:
    """The frames of spec 9.6, taken from the rendered video."""
    rendered = paths.render_path(clip.id, variant)
    if not rendered.is_file():
        raise FileNotFoundError(f"no rendered video for clip {clip.id}: run `doorwatch render`")
    record = load_ingest(clip.id)
    states = fusion_stage.load_states(clip.id, variant)
    fps = cfg.render.fps
    n_frames = video.probe(rendered, count_frames=True).n_frames
    changes = _state_changes(states, n_frames, fps, record.video.fps)

    quarter, half = round(0.25 * (n_frames - 1)), round(0.5 * (n_frames - 1))
    wanted = [(0, "start"), (quarter, "25pct"), (half, "50pct"), (n_frames - 1, "end")]
    for j, change in changes:
        for offset in range(-_NEIGHBOURS, _NEIGHBOURS):
            label = f"m{-offset}" if offset < 0 else f"p{offset + 1}"
            if 0 <= j + offset < n_frames:
                wanted.append((j + offset, f"change_{change}_{label}"))
    wanted.sort(key=lambda item: item[0])
    small_at = min(n_frames - 1, changes[-1][0] + round(fps / 2)) if changes else half

    indices = sorted({j for j, _ in wanted} | {small_at})
    decoded = dict(zip(indices, video.read_frames(rendered, indices), strict=True))

    directory = paths.ensure_dir(paths.review_dir(clip.id, variant))
    for old in directory.glob("f[0-9]*.png"):
        old.unlink()
    written: list[Path] = []
    tiles: list[tuple[str, Image.Image]] = []
    for j, reason in wanted:
        name = f"f{j:04d}_{reason}"
        image = Image.fromarray(decoded[j])
        path = directory / f"{name}.png"
        image.save(path)
        written.append(path)
        tiles.append((name, image.resize((_TILE_W, _TILE_H), Image.Resampling.LANCZOS)))
    sheet = directory / "sheet.jpg"
    _write_sheet(sheet, tiles)
    small = directory / "small_360.png"
    Image.fromarray(decoded[small_at]).resize((_TILE_W, _TILE_H), Image.Resampling.LANCZOS).save(
        small
    )
    return ReviewFrames(frames=written, sheet=sheet, small=small)
