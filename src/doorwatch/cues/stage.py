"""Stage 2 (spec 8.2): cached perception in, cue events out, and the cue timeline plot."""

import logging
import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from doorwatch import paths
from doorwatch.config import Config, config_hash
from doorwatch.cues.detectors import compute_cues
from doorwatch.cues.features import FeatureExtractor, TrackFeatures
from doorwatch.io import cache
from doorwatch.io.ingest import is_cached as ingest_is_cached
from doorwatch.io.ingest import load_ingest
from doorwatch.io.manifest import ClipSource
from doorwatch.perception.stage import load_perception
from doorwatch.schemas import CueEvent, CueName, Stage

log = logging.getLogger(__name__)


class StaleUpstreamError(RuntimeError):
    """An earlier stage has no output for the current config. Stages never run it themselves."""


class CuesSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    clip_id: str
    n_events: int  # start and end events
    counts: dict[CueName, int]  # start events per cue
    cached: bool = False


def require_perception(clip: ClipSource, cfg: Config) -> None:
    """Raise `StaleUpstreamError` unless ingest and perception match the current config."""

    def stale(command: str) -> StaleUpstreamError:
        return StaleUpstreamError(
            f"{clip.id}: {command} output is missing or stale: "
            f"run `doorwatch {command} --clip {clip.id}` first"
        )

    ingest = cache.read_meta(clip.id, Stage.INGEST)
    if ingest is None or not ingest_is_cached(clip, cfg):
        raise stale("ingest")
    path = paths.detections_meta_path(clip.id)
    if not path.is_file():
        raise stale("perceive")
    detections = cache.StageMeta.model_validate(cache.read_json(path))
    if detections.upstream_hash != ingest.stage_hash or not cache.is_fresh(
        clip.id,
        Stage.PERCEPTION,
        config_hash(cfg, Stage.PERCEPTION),
        detections.stage_hash,
        outputs=[paths.stage_path(clip.id, Stage.PERCEPTION)],
    ):
        raise stale("perceive")


def _config_hash(clip: ClipSource, cfg: Config) -> str:
    facts = {"camera": clip.camera, "zones": clip.zones.model_dump(mode="json")}
    return cache.combine_hash(config_hash(cfg, Stage.CUES), cache.hash_obj(facts))


def require_fresh(clip: ClipSource, cfg: Config) -> None:
    """Raise `StaleUpstreamError` unless the cached cues and all before them are current."""
    require_perception(clip, cfg)
    if not cache.is_fresh(
        clip.id,
        Stage.CUES,
        _config_hash(clip, cfg),
        cache.upstream_hash(clip.id, Stage.PERCEPTION),
        outputs=[paths.stage_path(clip.id, Stage.CUES)],
    ):
        raise StaleUpstreamError(
            f"{clip.id}: cues output is missing or stale: "
            f"run `doorwatch cues --clip {clip.id}` first"
        )


def is_fresh(clip: ClipSource, cfg: Config) -> bool:
    try:
        require_fresh(clip, cfg)
    except (StaleUpstreamError, FileNotFoundError):
        return False
    return True


def run_cues(clip: ClipSource, cfg: Config, *, force: bool = False) -> CuesSummary:
    require_perception(clip, cfg)
    if not force and is_fresh(clip, cfg):
        log.debug("%s: cues are cached", clip.id)
        return load_summary(clip.id).model_copy(update={"cached": True})

    events = compute_cues(
        load_perception(clip.id),
        cfg.cues,
        min_keypoint_conf=cfg.perception.min_keypoint_conf,
        camera=clip.camera,
        entry=clip.zones.entry,
        lock=clip.zones.lock,
        track_end_after_s=cfg.perception.tracker.lost_track_buffer_s,
    )
    paths.stage_meta_path(clip.id, Stage.CUES).unlink(missing_ok=True)
    cache.write_jsonl(paths.stage_path(clip.id, Stage.CUES), events)
    summary = CuesSummary(
        clip_id=clip.id,
        n_events=len(events),
        counts=dict(Counter(e.cue for e in events if e.active)),
    )
    cache.write_meta(
        clip.id,
        Stage.CUES,
        _config_hash(clip, cfg),
        cache.upstream_hash(clip.id, Stage.PERCEPTION),
        extra=summary.model_dump(mode="json", exclude={"cached"}),
    )
    return summary


def _not_run(clip_id: str) -> FileNotFoundError:
    return FileNotFoundError(f"no cues output for clip {clip_id}: run `doorwatch cues` first")


def load_summary(clip_id: str) -> CuesSummary:
    meta = cache.read_meta(clip_id, Stage.CUES)
    if meta is None:
        raise _not_run(clip_id)
    return CuesSummary.model_validate(meta.extra)


def load_cues(clip_id: str) -> list[CueEvent]:
    path = paths.stage_path(clip_id, Stage.CUES)
    if not path.is_file():
        raise _not_run(clip_id)
    return cache.read_jsonl(path, CueEvent)


# The timeline plot


def _intervals(
    events: Sequence[CueEvent], end_t: float
) -> list[tuple[CueName, int | None, float, float]]:
    """(cue, track, start, end) per interval. A cue still open at the end runs to `end_t`."""
    started: dict[tuple[CueName, int | None], float] = {}
    out = []
    for event in events:
        key = (event.cue, event.track_id)
        if event.active:
            started.setdefault(key, event.t)  # the second dwell threshold extends the first
        elif key in started:
            out.append((*key, started.pop(key), event.t))
    return out + [(*key, start, end_t) for key, start in started.items()]


def write_cue_plot(clip: ClipSource, cfg: Config) -> Path:
    """Cue intervals over time, above the features the thresholds are applied to."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    frames = load_perception(clip.id)
    events = load_cues(clip.id)
    duration = load_ingest(clip.id).video.duration_s
    static = clip.camera == "static"
    extractor = FeatureExtractor(
        cfg.perception.min_keypoint_conf,
        cfg.cues,
        entry=clip.zones.entry if static else None,
        lock=clip.zones.lock if static else None,
    )
    features: defaultdict[int, dict[int, TrackFeatures]] = defaultdict(dict)  # track, frame
    for frame in frames:
        for item in extractor.step(frame):
            features[item.track_id][frame.frame_idx] = item

    names = list(CueName)
    tracks = sorted(set(features) | {e.track_id for e in events if e.track_id is not None})
    colors = {track: f"C{n % 10}" for n, track in enumerate(tracks)}

    fig, axes = plt.subplots(
        5,
        1,
        sharex=True,
        figsize=(14, 13),
        dpi=100,
        height_ratios=[2.4, 1, 1, 1, 1],
        layout="constrained",
    )
    top, limbs, knees, yaw, body = axes

    min_width = duration * 0.004  # momentary cues stay visible
    for cue, track, start, end in _intervals(events, duration):
        row = names.index(cue)
        offset = 0.0 if track is None else (tracks.index(track) % 3 - 1) * 0.22
        color = "0.4" if track is None else colors[track]
        top.barh(row + offset, max(end - start, min_width), left=start, height=0.22, color=color)
    top.set_yticks(range(len(names)), [name.value for name in names])
    top.set_ylim(len(names) - 0.5, -0.5)
    top.set_title(f"{clip.id}: cue intervals (colour = track)")

    times = [f.t for f in frames]

    def series(track: int, value) -> list[float]:
        found = (features[track].get(f.frame_idx) for f in frames)
        values = (None if item is None else value(item) for item in found)
        return [float("nan") if v is None else v for v in values]

    # Dots, so that a value with no neighbour on either side still shows.
    dots = {"marker": ".", "markersize": 3}
    for track in sorted(features):
        color, label = colors[track], f"P{track}"
        for axis, value in (
            (limbs, lambda f: f.max_limb_speed),
            (knees, lambda f: f.knee_angle_l),
            (yaw, lambda f: f.yaw),
            (body, lambda f: f.body_speed),
        ):
            axis.plot(times, series(track, value), color=color, label=label, **dots)
        right = series(track, lambda f: f.knee_angle_r)
        knees.plot(times, right, color=color, linestyle=":", **dots)
    for axis in axes[1:]:
        if all(math.isnan(y) for line in axis.lines for y in line.get_ydata()):
            note = "no data: the joints this needs were never visible"
            axis.text(0.5, 0.75, note, transform=axis.transAxes, ha="center", color="0.4")

    thresholds = (
        (limbs, cfg.cues.strike_speed_torso_per_s, "strike"),
        (knees, cfg.cues.crouch_knee_angle_deg, "crouch"),
        (body, cfg.cues.sneak_min_speed_torso_per_s, "sneak"),
    )
    for axis, value, name in thresholds:
        axis.axhline(value, color="black", linestyle="--", linewidth=1, label=f"{name} {value:g}")
    limbs.set_ylabel("largest limb speed\n(torso/s)")
    knees.set_ylabel("knee angle (deg)\nleft solid, right dotted")
    yaw.set_ylabel("yaw proxy")
    body.set_ylabel("body speed\n(torso/s)")
    body.set_xlabel("time (s)")
    body.set_xlim(0, duration)
    for axis in axes:
        axis.grid(True, alpha=0.3)
    for axis in axes[1:]:
        if axis.get_legend_handles_labels()[0]:
            axis.legend(loc="upper right", fontsize=8, ncols=4)

    path = paths.cue_plot_path(clip.id)
    paths.ensure_dir(path.parent)
    fig.savefig(path)
    plt.close(fig)
    return path
