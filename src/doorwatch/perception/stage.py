"""Stage 1 (spec 8.1): detection, then tracking and smoothing, each cached on its own.

The model output is stored raw in `detections.jsonl`, so tracker and filter settings can be tuned
without running the model again.
"""

import logging
import time
from collections.abc import Callable, Sequence
from itertools import batched
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict

from doorwatch import paths
from doorwatch.config import Config, PerceptionConfig, config_hash
from doorwatch.doctor import pick_device
from doorwatch.io import cache, video
from doorwatch.io.ingest import load_ingest
from doorwatch.io.manifest import ClipSource
from doorwatch.perception.base import (
    PoseBackend,
    PoseResult,
    make_backend,
    motion_score,
    to_motion_gray,
)
from doorwatch.perception.tracking import PoseTracker, skeleton_ok
from doorwatch.schemas import FramePerception, Person, Stage

log = logging.getLogger(__name__)

_DETECTIONS = "detections"
# Bump when the tracking step writes something different for the same config, to rerun it.
# It is kept out of the meta hashes: `persons` is unchanged, so later stages stay valid.
_TRACKING_VERSION = "provisional-1"
_TILE_WIDTH = 640
_SHEET_FRACTIONS = (0.25, 0.5, 0.75)
_MATCH_IOU = 0.5
_MAX_DEVICE_DIFF_PX = 2.0
_RAW_RED = (255, 0, 0)
# By track id. No red, so the raw keypoints stay visible against the skeleton.
_TRACK_COLORS = ("#00E5FF", "#7CFF4F", "#FFD400", "#FF5CF0", "#4F8CFF", "#FF9F1C")

Triple = tuple[float, float, float]


class FrameDetections(BaseModel):
    """What the model found in one frame, before tracking."""

    model_config = ConfigDict(extra="forbid")

    frame_idx: int
    t: float
    boxes: list[tuple[float, float, float, float]]
    det_conf: list[float]
    kpts: list[list[Triple]]  # per detection: 17 x (x, y, conf)
    motion_score: float

    def to_result(self) -> PoseResult:
        if not self.det_conf:
            return PoseResult.empty()
        kpts = np.array(self.kpts, dtype=np.float32)
        return PoseResult.create(
            np.array(self.boxes), np.array(self.det_conf), kpts[..., :2], kpts[..., 2]
        )


class PerceptionSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    clip_id: str
    n_frames: int
    fps: float
    backend: str
    model_id: str
    device: str
    infer_fps: float
    stage_fps: float
    n_tracks: int
    frames_with_person: int
    frames_with_skeleton: int
    skeleton_frame_share: float
    jitter_raw_px: float | None  # None without three consecutive detections of a visible joint
    jitter_smooth_px: float | None
    tracking_version: str | None = None
    detection_cached: bool
    tracking_cached: bool


class DeviceBenchmark(BaseModel):
    model_config = ConfigDict(extra="forbid")

    clip_id: str
    n_frames: int
    fps: dict[str, float]  # by device
    median_kpt_diff_px: float | None  # accelerator against cpu
    n_compared: int  # joints
    chosen: str


# Step 1: detection


def _detection_config_hash(cfg: PerceptionConfig, device: str) -> str:
    return cache.hash_obj(
        {
            "backend": cfg.backend,
            "det_threshold": cfg.det_threshold,
            "motion_downscale_px": cfg.motion_downscale_px,
            "device": device,
        }
    )


def _read_detection_meta(clip_id: str) -> cache.StageMeta | None:
    path = paths.detections_meta_path(clip_id)
    if not path.is_file():
        return None
    return cache.StageMeta.model_validate(cache.read_json(path))


def _fresh_detections(clip_id: str, cfg: PerceptionConfig, upstream: str) -> cache.StageMeta | None:
    """The meta of the cached detections if they still match. Never loads torch."""
    meta = _read_detection_meta(clip_id)
    if meta is None or not paths.detections_path(clip_id).is_file():
        return None
    device = meta.extra["device"]
    # The same request as last time, or an explicit request for the device that was used.
    if cfg.device not in (device, meta.extra["requested_device"]):
        return None
    if meta.config_hash != _detection_config_hash(cfg, device) or meta.upstream_hash != upstream:
        return None
    return meta


def _detect(
    clip_id: str, cfg: PerceptionConfig, upstream: str, backend: PoseBackend
) -> cache.StageMeta:
    fps = load_ingest(clip_id).video.fps
    records: list[FrameDetections] = []
    previous: np.ndarray | None = None
    timed: list[tuple[int, float]] = []  # frames and seconds per model call
    # An interrupted run must not leave old hashes vouching for new detections.
    paths.detections_meta_path(clip_id).unlink(missing_ok=True)

    started = time.perf_counter()
    for batch in batched(video.iter_frames(paths.source_video_path(clip_id)), cfg.batch_size):
        before = time.perf_counter()
        results = backend.predict(batch)
        timed.append((len(batch), time.perf_counter() - before))
        for frame, result in zip(batch, results, strict=True):
            gray = to_motion_gray(frame, cfg.motion_downscale_px)
            index = len(records)
            triples = np.concatenate([result.kpts_xy, result.kpts_conf[..., None]], axis=2)
            records.append(
                FrameDetections(
                    frame_idx=index,
                    t=index / fps,
                    boxes=result.xyxy.tolist(),
                    det_conf=result.det_conf.tolist(),
                    kpts=triples.tolist(),
                    motion_score=motion_score(previous, gray),
                )
            )
            previous = gray
    wall = time.perf_counter() - started

    cache.write_jsonl(paths.detections_path(clip_id), records)
    steady = timed[1:] or timed  # the first batch is warm-up
    seconds = sum(s for _, s in steady)
    config = _detection_config_hash(cfg, backend.device)
    meta = cache.StageMeta(
        clip_id=clip_id,
        stage=_DETECTIONS,
        variant=None,
        config_hash=config,
        upstream_hash=upstream,
        stage_hash=cache.combine_hash(config, upstream),
        git_sha=cache.git_sha(),
        created_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        extra={
            "backend": backend.name,
            "model_id": backend.model_id,
            "device": backend.device,
            "requested_device": cfg.device,
            "n_frames": len(records),
            "infer_fps": sum(n for n, _ in steady) / max(seconds, 1e-9),
            "stage_fps": len(records) / max(wall, 1e-9),
        },
    )
    cache.write_json(paths.detections_meta_path(clip_id), meta)
    return meta


# Step 2: tracking and smoothing


def _jitter(frames: Sequence[FramePerception], min_conf: float) -> tuple[float | None, ...]:
    """Median second difference in pixels of the visible joints, raw and smoothed."""
    # Only real detections count: a held pose repeats itself and would look perfectly steady.
    seen = [{p.track_id: p for p in f.persons if p.held == 0} for f in frames]
    raw: list[np.ndarray] = []
    smooth: list[np.ndarray] = []
    for a, b, c in zip(seen, seen[1:], seen[2:], strict=False):
        for track_id in a.keys() & b.keys() & c.keys():
            triple = [a[track_id], b[track_id], c[track_id]]
            xs_raw = np.array([p.kpts_raw for p in triple])
            xs = np.array([p.kpts for p in triple])
            visible = (xs_raw[..., 2] >= min_conf).all(axis=0)
            for values, out in ((xs_raw, raw), (xs, smooth)):
                second = values[2, :, :2] - 2 * values[1, :, :2] + values[0, :, :2]
                out.append(np.linalg.norm(second[visible], axis=1))
    return tuple(
        float(np.median(np.concatenate(v))) if sum(map(len, v)) else None for v in (raw, smooth)
    )


def _track(
    clip_id: str, cfg: Config, detection: cache.StageMeta, *, detection_cached: bool
) -> PerceptionSummary:
    fps = load_ingest(clip_id).video.fps
    detections = cache.read_jsonl(paths.detections_path(clip_id), FrameDetections)
    paths.stage_meta_path(clip_id, Stage.PERCEPTION).unlink(missing_ok=True)

    tracker = PoseTracker(cfg.perception, fps)
    frames: list[FramePerception] = []
    for d in detections:
        persons = tracker.update(d.to_result(), d.frame_idx)
        frames.append(
            FramePerception(
                frame_idx=d.frame_idx,
                t=d.t,
                persons=persons,
                provisional=tracker.last_provisional,
                motion_score=d.motion_score,
            )
        )
    cache.write_jsonl(paths.stage_path(clip_id, Stage.PERCEPTION), frames)

    min_conf = cfg.perception.min_keypoint_conf
    joints = cfg.perception.skeleton_min_joints
    with_skeleton = sum(any(skeleton_ok(p, min_conf, joints) for p in f.persons) for f in frames)
    jitter_raw, jitter_smooth = _jitter(frames, min_conf)
    extra = detection.extra
    summary = PerceptionSummary(
        clip_id=clip_id,
        n_frames=len(frames),
        fps=fps,
        backend=extra["backend"],
        model_id=extra["model_id"],
        device=extra["device"],
        infer_fps=extra["infer_fps"],
        stage_fps=extra["stage_fps"],
        n_tracks=len({p.track_id for f in frames for p in f.persons}),
        frames_with_person=sum(bool(f.persons) for f in frames),
        frames_with_skeleton=with_skeleton,
        skeleton_frame_share=with_skeleton / len(frames) if frames else 0.0,
        jitter_raw_px=jitter_raw,
        jitter_smooth_px=jitter_smooth,
        tracking_version=_TRACKING_VERSION,
        detection_cached=detection_cached,
        tracking_cached=False,
    )
    cache.write_meta(
        clip_id,
        Stage.PERCEPTION,
        config_hash(cfg, Stage.PERCEPTION),
        detection.stage_hash,
        extra=summary.model_dump(mode="json"),
    )
    return summary


def run_perception(
    clip: ClipSource, cfg: Config, *, force: bool = False, backend: PoseBackend | None = None
) -> PerceptionSummary:
    """Run whatever is out of date. The model is only loaded when detection has to run."""
    upstream = cache.upstream_hash(clip.id, Stage.INGEST)
    detection = None if force else _fresh_detections(clip.id, cfg.perception, upstream)
    detection_cached = detection is not None
    if detection is None:
        backend = backend or make_backend(cfg.perception)
        detection = _detect(clip.id, cfg.perception, upstream, backend)

    if (
        detection_cached
        and cache.is_fresh(
            clip.id,
            Stage.PERCEPTION,
            config_hash(cfg, Stage.PERCEPTION),
            detection.stage_hash,
            outputs=[paths.stage_path(clip.id, Stage.PERCEPTION)],
        )
        and load_summary(clip.id).tracking_version == _TRACKING_VERSION
    ):
        log.debug("%s: perception is cached", clip.id)
        cached = {"detection_cached": True, "tracking_cached": True}
        return load_summary(clip.id).model_copy(update=cached)
    return _track(clip.id, cfg, detection, detection_cached=detection_cached)


def _not_run(clip_id: str) -> FileNotFoundError:
    return FileNotFoundError(
        f"no perception output for clip {clip_id}: run `doorwatch perceive` first"
    )


def load_summary(clip_id: str) -> PerceptionSummary:
    meta = cache.read_meta(clip_id, Stage.PERCEPTION)
    if meta is None:
        raise _not_run(clip_id)
    return PerceptionSummary.model_validate(meta.extra)


def load_perception(clip_id: str) -> list[FramePerception]:
    path = paths.stage_path(clip_id, Stage.PERCEPTION)
    if not path.is_file():
        raise _not_run(clip_id)
    return cache.read_jsonl(path, FramePerception)


# Debug output


def _draw(frame: np.ndarray, persons: Sequence[Person], min_conf: float) -> np.ndarray:
    """A copy of the RGB frame with boxes, smoothed skeletons and `P<id>` labels."""
    import cv2
    import supervision as sv
    from PIL import Image, ImageDraw, ImageFont

    scale = max(1.0, frame.shape[1] / _TILE_WIDTH)
    thickness = round(2 * scale)
    # supervision and OpenCV colours are BGR.
    bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    palette = sv.ColorPalette.from_hex(list(_TRACK_COLORS))
    for person in persons:
        color = palette.by_idx(person.track_id - 1)
        kpts = np.array(person.kpts, dtype=np.float32)
        key_points = sv.KeyPoints(xy=kpts[None, :, :2], visible=kpts[None, :, 2] >= min_conf)
        bgr = sv.EdgeAnnotator(color=color, thickness=thickness).annotate(bgr, key_points)
        bgr = sv.VertexAnnotator(color=color, radius=round(2.5 * scale)).annotate(bgr, key_points)
        x1, y1, x2, y2 = (round(v) for v in person.box_xyxy)
        cv2.rectangle(bgr, (x1, y1), (x2, y2), color.as_bgr(), thickness)

    image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(paths.fonts_dir() / "JetBrainsMono-Medium.ttf", round(14 * scale))
    for person in persons:
        color = palette.by_idx(person.track_id - 1)
        x, y = person.box_xyxy[0], max(person.box_xyxy[1] - 18 * scale, 0)
        label = f"P{person.track_id}"
        draw.rectangle(draw.textbbox((x, y), label, font=font), fill=color.as_rgb())
        draw.text((x, y), label, font=font, fill=(0, 0, 0))
    return np.array(image)


def write_debug_video(clip: ClipSource, cfg: Config) -> Path:
    """Every frame with its skeletons, held poses included, at the clip's own frame rate."""
    frames = load_perception(clip.id)
    info = load_ingest(clip.id).video
    path = paths.debug_video_path(clip.id)
    source = video.iter_frames(paths.source_video_path(clip.id))
    with video.VideoWriter(path, info.width, info.height, info.fps_fraction) as writer:
        for frame, record in zip(source, frames, strict=True):
            writer.write(_draw(frame, record.persons, cfg.perception.min_keypoint_conf))
    return path


def _sheet_indices(frames: Sequence[FramePerception]) -> list[int]:
    """Three frames spread over the part with a person, then three consecutive ones."""
    pool = [f.frame_idx for f in frames if f.persons] or [f.frame_idx for f in frames]
    spread = [pool[round(q * (len(pool) - 1))] for q in _SHEET_FRACTIONS]
    return spread + [min(spread[1] + k, len(frames) - 1) for k in range(3)]


def write_debug_sheet(clip: ClipSource, cfg: Config) -> Path:
    """Six tiles for judging perception by eye. Raw keypoints are the small red dots."""
    from PIL import Image, ImageDraw, ImageFont

    frames = load_perception(clip.id)
    indices = _sheet_indices(frames)
    min_conf = cfg.perception.min_keypoint_conf
    images = video.read_frames(paths.source_video_path(clip.id), indices)
    font = ImageFont.truetype(paths.fonts_dir() / "JetBrainsMono-Medium.ttf", 18)

    height, width = images[0].shape[:2]
    tile_size = (_TILE_WIDTH, round(height * _TILE_WIDTH / width))
    sheet = Image.new("RGB", (3 * tile_size[0], 2 * tile_size[1]))
    for n, (index, frame) in enumerate(zip(indices, images, strict=True)):
        persons = frames[index].persons
        image = Image.fromarray(_draw(frame, persons, min_conf))
        draw = ImageDraw.Draw(image)
        radius = 1.5 * max(1.0, width / _TILE_WIDTH)
        for person in persons:
            for x, y, conf in person.kpts_raw or []:
                if conf >= min_conf:
                    box = (x - radius, y - radius, x + radius, y + radius)
                    draw.ellipse(box, fill=_RAW_RED)
        tile = image.resize(tile_size, Image.Resampling.LANCZOS)
        caption = f"frame {index}  t={frames[index].t:.2f} s"
        draw = ImageDraw.Draw(tile)
        corner = (8, tile.height - 30)  # bottom left, clear of the labels above the boxes
        draw.rectangle(draw.textbbox(corner, caption, font=font), fill=(0, 0, 0))
        draw.text(corner, caption, font=font, fill=(255, 255, 255))
        sheet.paste(tile, ((n % 3) * tile_size[0], (n // 3) * tile_size[1]))

    path = paths.debug_sheet_path(clip.id)
    paths.ensure_dir(path.parent)
    sheet.save(path, quality=90)
    return path


# Device benchmark


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    width = max(0.0, float(min(a[2], b[2]) - max(a[0], b[0])))
    height = max(0.0, float(min(a[3], b[3]) - max(a[1], b[1])))
    inter = width * height
    union = float((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])) - inter
    return inter / union if union > 0 else 0.0


def _keypoint_diffs(a: PoseResult, b: PoseResult, min_conf: float) -> list[float]:
    """Pixel distances of the joints visible in both, over detections matched by box IoU."""
    pairs = sorted(
        ((_iou(a.xyxy[i], b.xyxy[j]), i, j) for i in range(len(a)) for j in range(len(b))),
        reverse=True,
    )
    used_a: set[int] = set()
    used_b: set[int] = set()
    diffs: list[float] = []
    for iou, i, j in pairs:
        if iou < _MATCH_IOU or i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        both = (a.kpts_conf[i] > min_conf) & (b.kpts_conf[j] > min_conf)
        diffs += np.linalg.norm(a.kpts_xy[i][both] - b.kpts_xy[j][both], axis=1).tolist()
    return diffs


def benchmark_devices(
    clip: ClipSource,
    cfg: Config,
    *,
    n_frames: int = 20,
    make: Callable[[PerceptionConfig, str], PoseBackend] = make_backend,
) -> DeviceBenchmark:
    """Time cpu and the accelerator on frames from the middle of the clip (spec 8.1)."""
    total = load_ingest(clip.id).video.n_frames
    n_frames = min(n_frames, total)
    frames = list(
        video.iter_frames(
            paths.source_video_path(clip.id),
            start_frame=(total - n_frames) // 2,
            max_frames=n_frames,
        )
    )
    accelerator = pick_device("auto")
    devices = ["cpu"] if accelerator == "cpu" else ["cpu", accelerator]
    size = cfg.perception.batch_size

    fps: dict[str, float] = {}
    results: dict[str, list[PoseResult]] = {}
    for device in devices:
        backend = make(cfg.perception, device)
        backend.predict(frames[:size])  # warm-up
        before = time.perf_counter()
        results[device] = [r for batch in batched(frames, size) for r in backend.predict(batch)]
        fps[device] = len(frames) / max(time.perf_counter() - before, 1e-9)

    diffs: list[float] = []
    if accelerator != "cpu":
        for a, b in zip(results["cpu"], results[accelerator], strict=True):
            diffs += _keypoint_diffs(a, b, cfg.perception.min_keypoint_conf)
    median = float(np.median(diffs)) if diffs else None
    faster = accelerator != "cpu" and fps[accelerator] > fps["cpu"]
    agrees = median is not None and median <= _MAX_DEVICE_DIFF_PX
    result = DeviceBenchmark(
        clip_id=clip.id,
        n_frames=len(frames),
        fps=fps,
        median_kpt_diff_px=median,
        n_compared=len(diffs),
        chosen=accelerator if faster and agrees else "cpu",
    )
    cache.write_json(paths.device_benchmark_path(), result)
    return result
