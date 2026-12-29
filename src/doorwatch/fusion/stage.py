"""Stage 4 (spec 8.4): cached cues and decisions in, one `FrameState` per frame out."""

import logging
from collections import Counter

from pydantic import BaseModel, ConfigDict

from doorwatch import paths
from doorwatch.config import Config, config_hash
from doorwatch.cues.stage import StaleUpstreamError, load_cues
from doorwatch.fusion.state_machine import first_time, fuse, max_state
from doorwatch.io import cache
from doorwatch.io.manifest import ClipSource
from doorwatch.perception.stage import load_perception
from doorwatch.reasoning import stage as reasoning_stage
from doorwatch.schemas import FrameState, Stage, State

log = logging.getLogger(__name__)


class FusionSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    clip_id: str
    variant: str | None
    max_state: State
    t_first_suspicious: float | None
    t_alert: float | None
    t_first_person: float | None
    state_frames: dict[State, int]
    cached: bool = False


def _config_hash(cfg: Config) -> str:
    extra = cache.hash_obj({"dwell_cue_only_s": cfg.cues.dwell_cue_only_s})
    return cache.combine_hash(config_hash(cfg, Stage.FUSION), extra)


def _fresh(clip: ClipSource, cfg: Config, variant: str | None) -> bool:
    return cache.is_fresh(
        clip.id,
        Stage.FUSION,
        _config_hash(cfg),
        cache.upstream_hash(clip.id, Stage.REASONER, variant),
        variant=variant,
        outputs=[paths.stage_path(clip.id, Stage.FUSION, variant=variant)],
    )


def is_fresh(clip: ClipSource, cfg: Config, *, variant: str | None = None) -> bool:
    try:
        reasoning_stage.require_fresh(clip, cfg, variant=variant)
    except (StaleUpstreamError, FileNotFoundError):
        return False
    return _fresh(clip, cfg, variant)


def run_fusion(
    clip: ClipSource, cfg: Config, *, variant: str | None = None, force: bool = False
) -> FusionSummary:
    """Never runs the reasoner: stale or missing decisions raise `StaleUpstreamError`."""
    reasoning_stage.require_fresh(clip, cfg, variant=variant)
    if not force and _fresh(clip, cfg, variant):
        log.debug("%s: fusion is cached", clip.id)
        return load_summary(clip.id, variant).model_copy(update={"cached": True})

    states = fuse(
        load_perception(clip.id),
        reasoning_stage.load_decisions(clip.id, variant),
        load_cues(clip.id),
        cfg.fusion,
        dwell_cue_only_s=cfg.cues.dwell_cue_only_s,
    )
    paths.stage_meta_path(clip.id, Stage.FUSION, variant).unlink(missing_ok=True)
    cache.write_jsonl(paths.stage_path(clip.id, Stage.FUSION, variant=variant), states)
    summary = FusionSummary(
        clip_id=clip.id,
        variant=variant,
        max_state=max_state(states),
        t_first_suspicious=first_time(states, State.SUSPICIOUS),
        t_alert=first_time(states, State.ALERT),
        t_first_person=states[-1].first_person_t if states else None,
        state_frames=dict(Counter(s.state for s in states)),
    )
    cache.write_meta(
        clip.id,
        Stage.FUSION,
        _config_hash(cfg),
        cache.upstream_hash(clip.id, Stage.REASONER, variant),
        variant=variant,
        extra=summary.model_dump(mode="json", exclude={"cached"}),
    )
    return summary


def _not_run(clip_id: str) -> FileNotFoundError:
    return FileNotFoundError(f"no fusion output for clip {clip_id}: run `doorwatch fuse` first")


def load_summary(clip_id: str, variant: str | None = None) -> FusionSummary:
    meta = cache.read_meta(clip_id, Stage.FUSION, variant)
    if meta is None:
        raise _not_run(clip_id)
    return FusionSummary.model_validate(meta.extra)


def load_states(clip_id: str, variant: str | None = None) -> list[FrameState]:
    path = paths.stage_path(clip_id, Stage.FUSION, variant=variant)
    if not path.is_file():
        raise _not_run(clip_id)
    return cache.read_jsonl(path, FrameState)
