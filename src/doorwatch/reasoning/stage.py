"""Stage 3 (spec 8.3): one activity decision per window, with its measured latency.

`variant` is only a cache namespace. Config overrides are applied by the caller.
"""

import json
import logging
import math
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict

from doorwatch import paths
from doorwatch.config import Config, config_hash, prompt_sha
from doorwatch.cues import stage as cues_stage
from doorwatch.cues.detectors import active_cues_at
from doorwatch.cues.stage import StaleUpstreamError
from doorwatch.io import cache, video
from doorwatch.io.ingest import IngestRecord, load_ingest
from doorwatch.io.manifest import ClipSource
from doorwatch.perception.stage import load_perception
from doorwatch.reasoning.base import (
    Reasoner,
    ReasonerReply,
    ReasonerRequest,
    make_reasoner,
    no_person_output,
    risk_for,
)
from doorwatch.reasoning.prompts import fill, load_template, reasoner_schema
from doorwatch.reasoning.sampling import build_images, cue_hint_text, sample_frame_idxs
from doorwatch.reasoning.scheduler import Tick, Trigger, make_ticks, run_schedule
from doorwatch.schemas import (
    Activity,
    CueEvent,
    CueName,
    FramePerception,
    RiskLevel,
    Stage,
    WindowDecision,
)

log = logging.getLogger(__name__)

_RULE = "rule"  # backend of a `no_person` decision: no model call was made
_EPS = 1e-6


class ReasoningSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    clip_id: str
    variant: str | None
    backend: str
    model: str
    schedule: str
    n_ticks: int
    n_model_calls: int
    n_dropped: int
    n_no_person: int
    n_invalid: int
    n_retried: int
    latency_median_s: float | None  # over model calls; None when there were none
    latency_p90_s: float | None
    latency_max_s: float | None
    activities: dict[Activity, int]  # over all decisions
    prompt_sha: str
    cached: bool = False


@dataclass(frozen=True)
class _Call:
    frame_idxs: list[int]
    images: list[bytes]
    cropped: bool
    cue_hints: str
    reply: ReasonerReply


def _frame_at(t: float, record: IngestRecord) -> int:
    """The index of the frame current at `t`."""
    return min(math.floor(t * record.video.fps + _EPS), record.video.n_frames - 1)


def _ticks(record: IngestRecord, cfg: Config) -> list[Tick]:
    return make_ticks(record.video.duration_s, cfg.reasoner.window_s, cfg.reasoner.stride_s)


def _trigger(
    tick: Tick,
    record: IngestRecord,
    perception: Sequence[FramePerception],
    events: Sequence[CueEvent],
) -> Trigger | None:
    if perception[_frame_at(tick.t_end, record)].persons:
        return "track"
    active = active_cues_at(events, tick.t_end)
    return "motion" if any(cue is CueName.MOTION_NO_PERSON for cue, _ in active) else None


def _sample(tick: Tick, record: IngestRecord, cfg: Config) -> list[int]:
    return sample_frame_idxs(
        tick.t_start,
        tick.t_end,
        cfg.reasoner.frames_per_window,
        record.video.fps,
        record.video.n_frames,
    )


def require_fresh(clip: ClipSource, cfg: Config, *, variant: str | None = None) -> None:
    """Raise `StaleUpstreamError` unless the cached decisions and all before them are current."""
    cues_stage.require_fresh(clip, cfg)
    if not cache.is_fresh(
        clip.id,
        Stage.REASONER,
        config_hash(cfg, Stage.REASONER),
        cache.upstream_hash(clip.id, Stage.CUES),
        variant=variant,
        outputs=[paths.stage_path(clip.id, Stage.REASONER, variant=variant)],
    ):
        flag = f" --variant {variant}" if variant else ""
        raise StaleUpstreamError(
            f"{clip.id}: reasoner output is missing or stale: "
            f"run `doorwatch reason --clip {clip.id}{flag}` first"
        )


def is_fresh(clip: ClipSource, cfg: Config, *, variant: str | None = None) -> bool:
    try:
        require_fresh(clip, cfg, variant=variant)
    except (StaleUpstreamError, FileNotFoundError):
        return False
    return True


def run_reasoning(
    clip: ClipSource,
    cfg: Config,
    *,
    variant: str | None = None,
    force: bool = False,
    reasoner: Reasoner | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> ReasoningSummary:
    cues_stage.require_fresh(clip, cfg)
    if not force and is_fresh(clip, cfg, variant=variant):
        log.debug("%s: reasoning is cached", clip.id)
        return load_summary(clip.id, variant).model_copy(update={"cached": True})
    if reasoner is None:
        reasoner = make_reasoner(cfg.reasoner)
        reasoner.warm_up()

    record = load_ingest(clip.id)
    perception = load_perception(clip.id)
    events = cues_stage.load_cues(clip.id)
    ticks = _ticks(record, cfg)
    template = load_template(paths.resolve(cfg.reasoner.prompt_file))
    schema = reasoner_schema()
    # Decoded up front, so that reading the video is not part of the measured latency.
    wanted = sorted({i for tick in ticks for i in _sample(tick, record, cfg)})
    decoded = video.read_frames(paths.source_video_path(clip.id), wanted)
    frames: dict[int, np.ndarray] = dict(zip(wanted, decoded, strict=True))

    def call(tick: Tick) -> tuple[_Call, float]:
        started = clock()
        idxs = _sample(tick, record, cfg)
        images, cropped = build_images(
            [frames[i] for i in idxs], [perception[i].persons for i in idxs], cfg.reasoner
        )
        active = active_cues_at(events, tick.t_end)
        hints = cue_hint_text(active, cfg.reasoner.pass_cue_hints)
        prompt = fill(
            template,
            n_frames=len(idxs),
            window_s=tick.t_end - tick.t_start,
            cue_hints=hints,
            schema=schema,
        )
        n_persons = len(perception[_frame_at(tick.t_end, record)].persons)
        reply = reasoner.decide(ReasonerRequest(prompt, images, active, n_persons))
        latency_s = clock() - started
        return _Call(idxs, images, cropped, hints, reply), latency_s

    results = run_schedule(
        ticks,
        cfg.reasoner.schedule,
        lambda tick: _trigger(tick, record, perception, events),
        call,
    )

    # An interrupted run must not leave old hashes vouching for new files.
    paths.stage_meta_path(clip.id, Stage.REASONER, variant).unlink(missing_ok=True)
    windows = paths.ensure_dir(paths.windows_dir(clip.id, variant))
    for old in windows.glob("*.jpg"):
        old.unlink()

    sha = prompt_sha(cfg)
    decisions: list[WindowDecision] = []
    previous: RiskLevel | None = None
    for result in results:
        if result.kind == "dropped":
            continue
        tick = result.tick
        common = {
            "window_idx": tick.idx,
            "t_start": tick.t_start,
            "t_end": tick.t_end,
            "latency_s": result.latency_s,
            "visible_from_t": tick.t_end + result.latency_s,
            "prompt_sha": sha,
        }
        if result.payload is None:
            decision = WindowDecision(
                **common,
                frame_idxs=[],
                output=no_person_output(),
                risk=RiskLevel.EMPTY,
                backend=_RULE,
                model="",
                raw="",
                triggered_by="none",
                attempts=0,
            )
        else:
            made = result.payload
            for n, image in enumerate(made.images, start=1):
                part = f"_{n}" if cfg.reasoner.layout == "multi_image" else ""
                (windows / f"w{tick.idx:03d}{part}.jpg").write_bytes(image)
            decision = WindowDecision(
                **common,
                frame_idxs=made.frame_idxs,
                output=made.reply.output,
                risk=risk_for(made.reply.output.activity, previous),
                backend=reasoner.backend,
                model=reasoner.model,
                raw=made.reply.raw,
                triggered_by=result.trigger,
                attempts=made.reply.attempts,
                valid=made.reply.valid,
                dropped_before=result.dropped_before,
                cue_hints=made.cue_hints,
                cropped=made.cropped,
                prompt_tokens=made.reply.prompt_tokens,
                output_tokens=made.reply.output_tokens,
            )
        previous = decision.risk
        decisions.append(decision)

    called = [d for d in decisions if d.backend != _RULE]
    latencies = [d.latency_s for d in called]
    summary = ReasoningSummary(
        clip_id=clip.id,
        variant=variant,
        backend=reasoner.backend,
        model=reasoner.model,
        schedule=cfg.reasoner.schedule,
        n_ticks=len(ticks),
        n_model_calls=len(called),
        n_dropped=sum(r.kind == "dropped" for r in results),
        n_no_person=len(decisions) - len(called),
        n_invalid=sum(not d.valid for d in called),
        n_retried=sum(d.attempts > 1 for d in called),
        latency_median_s=float(np.median(latencies)) if latencies else None,
        latency_p90_s=float(np.percentile(latencies, 90)) if latencies else None,
        latency_max_s=max(latencies, default=None),
        activities=dict(Counter(d.output.activity for d in decisions)),
        prompt_sha=sha,
    )
    cache.write_jsonl(paths.stage_path(clip.id, Stage.REASONER, variant=variant), decisions)
    cache.write_meta(
        clip.id,
        Stage.REASONER,
        config_hash(cfg, Stage.REASONER),
        cache.upstream_hash(clip.id, Stage.CUES),
        variant=variant,
        extra=summary.model_dump(mode="json", exclude={"cached"}),
    )
    return summary


def _not_run(clip_id: str) -> FileNotFoundError:
    return FileNotFoundError(f"no reasoner output for clip {clip_id}: run `doorwatch reason` first")


def load_summary(clip_id: str, variant: str | None = None) -> ReasoningSummary:
    meta = cache.read_meta(clip_id, Stage.REASONER, variant)
    if meta is None:
        raise _not_run(clip_id)
    return ReasoningSummary.model_validate(meta.extra)


def load_decisions(clip_id: str, variant: str | None = None) -> list[WindowDecision]:
    path = paths.stage_path(clip_id, Stage.REASONER, variant=variant)
    if not path.is_file():
        raise _not_run(clip_id)
    return cache.read_jsonl(path, WindowDecision)


def _cell(value: object) -> str:
    return " ".join(str(value).split()).replace("|", "\\|") or "-"


def write_decision_table(clip: ClipSource, cfg: Config, variant: str | None = None) -> Path:
    """One row per tick, dropped ones included. A log: the model's free text is shown here."""
    record = load_ingest(clip.id)
    perception = load_perception(clip.id)
    events = cues_stage.load_cues(clip.id)
    decisions = {d.window_idx: d for d in load_decisions(clip.id, variant)}
    summary = load_summary(clip.id, variant)

    lines = [f"# Decisions: {clip.id}" + (f" ({variant})" if variant else ""), ""]
    for key, value in summary.model_dump(mode="json", exclude={"cached", "clip_id"}).items():
        lines.append(f"- {key}: {json.dumps(value)}")
    headers = (
        "window", "t_start-t_end", "kind", "trigger", "activity", "confidence", "risk",
        "visible cues", "latency s", "visible from", "attempts", "valid", "cue hints", "evidence",
    )  # fmt: skip
    lines += ["", "| " + " | ".join(headers) + " |", "|" + " --- |" * len(headers)]
    for tick in _ticks(record, cfg):
        span = f"{tick.t_start:.2f}-{tick.t_end:.2f}"
        d = decisions.get(tick.idx)
        if d is None:
            trigger = _trigger(tick, record, perception, events)
            row = [tick.idx, span, "dropped", trigger] + ["-"] * (len(headers) - 4)
        else:
            row = [
                tick.idx,
                span,
                "no_person" if d.backend == _RULE else "model",
                d.triggered_by,
                d.output.activity.value,
                f"{d.output.confidence:.2f}",
                d.risk.value,
                ", ".join(cue.value for cue in d.output.visible_cues),
                f"{d.latency_s:.2f}",
                f"{d.visible_from_t:.2f}",
                d.attempts,
                "yes" if d.valid else "no",
                d.cue_hints,
                d.output.evidence,
            ]
        lines.append("| " + " | ".join(map(_cell, row)) + " |")

    path = paths.decision_table_path(clip.id, variant)
    paths.ensure_dir(path.parent)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def record_holdout_run(
    clip_ids: Sequence[str],
    cfg: Config,
    *,
    command: str,
    variant: str | None,
    computed: Sequence[str] | None = None,
) -> None:
    """Append the marker of spec 2.1 rule 5 to the holdout log.

    `computed`: the clips whose decisions this invocation produced, None when unknown.
    """
    line = {
        "timestamp": datetime.now(UTC).isoformat(),
        "git_sha": cache.git_sha(),
        "config_hash": config_hash(cfg, "all"),
        "variant": variant,
        "clips": list(clip_ids),
        "computed": None if computed is None else list(computed),
        "command": command,
    }
    path = paths.holdout_log_path()
    paths.ensure_dir(path.parent)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(line) + "\n")
