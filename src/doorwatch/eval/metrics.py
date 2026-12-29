"""Stage 7 (spec 10): cached states against what a human expects. Counts only.

The only stage that reads `expected` and `split` from the manifest.
"""

import json
import logging
from collections import Counter
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from doorwatch import paths
from doorwatch.config import (
    Config,
    ReasonerConfig,
    config_hash,
    default_row_id,
    variant_config,
)
from doorwatch.cues import stage as cues_stage
from doorwatch.fusion import stage as fusion_stage
from doorwatch.io import cache
from doorwatch.io.ingest import load_ingest
from doorwatch.io.manifest import ClipEntry, Manifest
from doorwatch.perception import stage as perception_stage
from doorwatch.perception.tracking import skeleton_ok
from doorwatch.reasoning import stage as reasoning_stage
from doorwatch.reasoning.base import Reasoner, ReasonerError, make_reasoner
from doorwatch.schemas import FramePerception, State

log = logging.getLogger(__name__)

Outcome = Literal[
    "correct", "missed", "false_alarm", "over_escalation", "under_escalation", "not_run"
]
# Spec 7.4: below this a clip is not eligible for the final video.
MIN_POSE_COVERAGE = 0.7

_ORDER = [State.IDLE, State.NORMAL, State.SUSPICIOUS, State.ALERT]
_UPSTREAM_ERRORS = (cues_stage.StaleUpstreamError, FileNotFoundError)


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ClipEval(_Model):
    clip_id: str
    split: Literal["dev", "holdout"]
    staged: bool
    publish_ok: bool
    expected_max_state: State
    evident_at_s: float | None
    labelled_by: str
    outcome: Outcome
    reached_max_state: State | None = None
    t_first_person: float | None = None
    t_first_suspicious: float | None = None
    t_alert: float | None = None
    time_to_alert_s: float | None = None
    time_to_suspicious_s: float | None = None
    n_ticks: int | None = None
    n_reasoner_calls: int | None = None
    n_dropped: int | None = None
    n_no_person: int | None = None
    n_invalid: int | None = None
    latency_median_s: float | None = None
    latency_p90_s: float | None = None
    latencies_s: list[float] = []  # one per model call, for the median over a whole row
    perception_fps: float | None = None
    pose_coverage: float | None = None
    n_tracks: int | None = None
    eligible_for_final: bool = False
    backend: str | None = None
    model: str | None = None
    duration_s: float | None = None


class Counts(_Model):
    n: int = 0
    correct: int = 0
    missed: int = 0
    false_alarm: int = 0
    over_escalation: int = 0
    under_escalation: int = 0
    not_run: int = 0
    n_expected_alert: int = 0
    n_expected_suspicious: int = 0
    n_expected_normal: int = 0


class RowEval(_Model):
    row_id: str
    label: str
    variant: str | None
    config_hash: str
    overrides: dict[str, Any]
    clips: list[ClipEval]
    dev: Counts
    holdout: Counts


class EvalReport(_Model):
    created_at: str
    git_sha: str
    default_row: str
    rows: list[RowEval]
    holdout_runs: list[dict[str, Any]]
    skeleton_min_joints: int
    min_keypoint_conf: float
    notes: list[str]


def classify(expected: State, reached: State) -> Outcome:
    """`expected` is NORMAL, SUSPICIOUS or ALERT."""
    if reached == expected:
        return "correct"
    if expected == State.ALERT:
        return "missed"
    if _ORDER.index(reached) < _ORDER.index(expected):
        return "under_escalation"
    if expected == State.NORMAL and reached == State.ALERT:
        return "false_alarm"
    return "over_escalation"


def pose_coverage(
    perception: Sequence[FramePerception],
    person_in_view_s: Sequence[tuple[float, float]] | None,
    min_keypoint_conf: float,
    min_joints: int,
) -> float | None:
    """Share (0..1) of the frames with a person in view that have a skeleton."""
    in_view = [
        frame
        for frame in perception
        if person_in_view_s is None
        or any(start <= frame.t <= end for start, end in person_in_view_s)
    ]
    if not in_view:
        return None
    covered = sum(
        any(skeleton_ok(p, min_keypoint_conf, min_joints) for p in frame.persons)
        for frame in in_view
    )
    return covered / len(in_view)


def _perception_fields(entry: ClipEntry, cfg: Config) -> dict[str, Any]:
    """What is known about a clip from a current perception cache, without any decision."""
    try:
        cues_stage.require_perception(entry.to_source(), cfg)
    except _UPSTREAM_ERRORS:
        return {}
    summary = perception_stage.load_summary(entry.id)
    coverage = pose_coverage(
        perception_stage.load_perception(entry.id),
        entry.expected.person_in_view_s,
        cfg.perception.min_keypoint_conf,
        cfg.perception.skeleton_min_joints,
    )
    return {
        "perception_fps": summary.infer_fps,
        "n_tracks": summary.n_tracks,
        "pose_coverage": coverage,
        "eligible_for_final": entry.source.publish_ok
        and coverage is not None
        and coverage >= MIN_POSE_COVERAGE,
        "duration_s": load_ingest(entry.id).video.duration_s,
    }


def _since(t: float | None, evident_at_s: float | None) -> float | None:
    return None if t is None or evident_at_s is None else t - evident_at_s


def evaluate_clip(entry: ClipEntry, cfg: Config, *, variant: str | None) -> ClipEval:
    """Read one clip's caches in one namespace. Never runs a stage."""
    expected = State(entry.expected.max_state)
    evident = entry.expected.evident_at_s
    known: dict[str, Any] = {
        "clip_id": entry.id,
        "split": entry.split,
        "staged": entry.staged,
        "publish_ok": entry.source.publish_ok,
        "expected_max_state": expected,
        "evident_at_s": evident,
        "labelled_by": entry.expected.labelled_by,
        **_perception_fields(entry, cfg),
    }
    if not fusion_stage.is_fresh(entry.to_source(), cfg, variant=variant):
        return ClipEval(outcome="not_run", **known)

    fusion = fusion_stage.load_summary(entry.id, variant)
    reasoning = reasoning_stage.load_summary(entry.id, variant)
    decisions = reasoning_stage.load_decisions(entry.id, variant)
    return ClipEval(
        **known,
        outcome=classify(expected, fusion.max_state),
        reached_max_state=fusion.max_state,
        t_first_person=fusion.t_first_person,
        t_first_suspicious=fusion.t_first_suspicious,
        t_alert=fusion.t_alert,
        time_to_alert_s=_since(fusion.t_alert, evident),
        time_to_suspicious_s=_since(fusion.t_first_suspicious, evident),
        n_ticks=reasoning.n_ticks,
        n_reasoner_calls=reasoning.n_model_calls,
        n_dropped=reasoning.n_dropped,
        n_no_person=reasoning.n_no_person,
        n_invalid=reasoning.n_invalid,
        latency_median_s=reasoning.latency_median_s,
        latency_p90_s=reasoning.latency_p90_s,
        # A `no_person` decision is a rule, not a model call.
        latencies_s=[d.latency_s for d in decisions if d.backend != "rule"],
        backend=reasoning.backend,
        model=reasoning.model,
    )


def count(clips: Sequence[ClipEval]) -> Counts:
    outcomes = Counter(c.outcome for c in clips)
    expected = Counter(c.expected_max_state for c in clips)
    return Counts(
        n=len(clips),
        n_expected_alert=expected[State.ALERT],
        n_expected_suspicious=expected[State.SUSPICIOUS],
        n_expected_normal=expected[State.NORMAL],
        **outcomes,
    )


def _holdout_runs() -> list[dict[str, Any]]:
    path = paths.holdout_log_path()
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").split("\n")
    return [json.loads(line) for line in lines if line.strip()]


def evaluate(manifest: Manifest, cfg: Config, *, rows: Sequence[str] | None = None) -> EvalReport:
    default = default_row_id(cfg)
    labels = {row.id: row for row in cfg.ablation}
    evaluated: list[RowEval] = []
    notes: list[str] = []
    for row_id in rows if rows is not None else [default]:
        row_cfg = variant_config(cfg, row_id)
        variant = None if row_id == default else row_id
        clips = [evaluate_clip(entry, row_cfg, variant=variant) for entry in manifest.clips]
        missing = [c.clip_id for c in clips if c.outcome == "not_run"]
        if missing:
            notes.append(f"row {row_id}: no current states for {', '.join(missing)}")
        evaluated.append(
            RowEval(
                row_id=row_id,
                label=labels[row_id].label,
                variant=variant,
                config_hash=config_hash(row_cfg, "all"),
                overrides=labels[row_id].set,
                clips=clips,
                dev=count([c for c in clips if c.split == "dev"]),
                holdout=count([c for c in clips if c.split == "holdout"]),
            )
        )
    return EvalReport(
        created_at=datetime.now(UTC).isoformat(),
        git_sha=cache.git_sha(),
        default_row=default,
        rows=evaluated,
        holdout_runs=_holdout_runs(),
        skeleton_min_joints=cfg.perception.skeleton_min_joints,
        min_keypoint_conf=cfg.perception.min_keypoint_conf,
        notes=notes,
    )


def run_ablation(
    manifest: Manifest,
    cfg: Config,
    *,
    holdout_run: bool,
    reasoner_factory: Callable[[ReasonerConfig], Reasoner] = make_reasoner,
    command: str = "",
) -> list[str]:
    """Produce the missing states of every ablation row (spec 10). Returns the notes."""
    default = default_row_id(cfg)
    entries = [e for e in manifest.clips if holdout_run or e.split == "dev"]
    notes: list[str] = []
    for row in cfg.ablation:
        row_cfg = variant_config(cfg, row.id)
        variant = None if row.id == default else row.id
        runnable: list[ClipEntry] = []
        for entry in entries:
            try:
                cues_stage.require_fresh(entry.to_source(), row_cfg)
            except _UPSTREAM_ERRORS as exc:
                notes.append(f"row {row.id}: skipped: {exc}")
                continue
            runnable.append(entry)

        holdout = [e.id for e in runnable if e.split == "holdout"]
        computed: list[str] = []  # holdout clips the reasoner ran on in this invocation
        reached_holdout = False
        reasoner: Reasoner | None = None
        try:
            for entry in runnable:
                reached_holdout = reached_holdout or entry.split == "holdout"
                clip = entry.to_source()
                if fusion_stage.is_fresh(clip, row_cfg, variant=variant):
                    continue
                decided = reasoning_stage.is_fresh(clip, row_cfg, variant=variant)
                # Built on first need: a fully cached row loads no model.
                if reasoner is None and not decided:
                    reasoner = reasoner_factory(row_cfg.reasoner)
                    reasoner.warm_up()
                log.info("row %s: %s", row.id, clip.id)
                try:
                    reasoning_stage.run_reasoning(clip, row_cfg, variant=variant, reasoner=reasoner)
                    if entry.split == "holdout" and not decided:
                        computed.append(clip.id)
                    fusion_stage.run_fusion(clip, row_cfg, variant=variant)
                    reasoning_stage.write_decision_table(clip, row_cfg, variant)
                except _UPSTREAM_ERRORS as exc:
                    notes.append(f"row {row.id}: skipped: {exc}")
        except ReasonerError as exc:
            notes.append(f"row {row.id}: stopped: {exc}")
        finally:
            # Also after a failure: what was computed must be on record.
            if reached_holdout:
                reasoning_stage.record_holdout_run(
                    holdout, row_cfg, command=command, variant=row.id, computed=computed
                )
    return notes
