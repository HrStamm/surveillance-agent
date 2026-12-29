"""Spec 8.4: nothing at time T depends on anything after T."""

import numpy as np

from doorwatch.fusion.state_machine import fuse
from doorwatch.perception.base import PoseResult
from doorwatch.perception.tracking import PoseTracker
from doorwatch.schemas import Activity, CueEvent, CueName, RiskLevel, State

N_FRAMES = 90


def _result(rng: np.random.Generator, boxes: np.ndarray) -> PoseResult:
    n = len(boxes)
    kpts = boxes[:, None, :2] + rng.uniform(0.0, 80.0, (n, 17, 2))
    return PoseResult.create(boxes, rng.uniform(0.3, 1.0, n), kpts, rng.uniform(0.0, 1.0, (n, 17)))


def _sequence(rng: np.random.Generator) -> list[PoseResult]:
    """Two walking people with noise and dropouts."""
    frames = []
    for i in range(N_FRAMES):
        boxes = np.array([[50 + 4 * i, 50, 130 + 4 * i, 250], [600 - 4 * i, 400, 680 - 4 * i, 600]])
        boxes = boxes[rng.permutation(2)][: 2 if rng.random() > 0.1 else 1]
        frames.append(_result(rng, boxes + rng.normal(0.0, 1.0, boxes.shape)))
    return frames


def _random_frame(rng: np.random.Generator) -> PoseResult:
    n = int(rng.integers(0, 4))
    top_left = rng.uniform(0.0, 600.0, (n, 2))
    return _result(rng, np.hstack([top_left, top_left + (80.0, 200.0)]))


def _run(cfg, frames: list[PoseResult]) -> list[tuple[list[str], list[str]]]:
    """Per frame the serialised persons and provisional detections."""
    tracker = PoseTracker(cfg.perception, fps=30.0)
    out = []
    for i, frame in enumerate(frames):
        persons = [p.model_dump_json() for p in tracker.update(frame, i)]
        out.append((persons, [p.model_dump_json() for p in tracker.last_provisional]))
    return out


def test_perception_does_not_depend_on_later_frames(cfg):
    frames = _sequence(np.random.default_rng(0))
    full = _run(cfg, frames)
    persons, provisional = zip(*full, strict=True)
    assert any(persons) and any(provisional), "both lists must occur for this test to mean anything"
    for cut in (0, 5, 9, 30, 60, 88):
        rng = np.random.default_rng(100 + cut)
        altered = frames[: cut + 1] + [_random_frame(rng) for _ in frames[cut + 1 :]]
        assert _run(cfg, altered)[: cut + 1] == full[: cut + 1], f"cut after frame {cut}"


FUSION_FPS = 30.0
FUSION_S = 20.0


def _random_decision(make_decision, rng: np.random.Generator, idx: int, visible_from_t: float):
    activities = [
        (Activity.WAITING, RiskLevel.NORMAL),
        (Activity.LOITERING, RiskLevel.SUSPICIOUS),
        (Activity.FORCING_DOOR, RiskLevel.BREAK_IN),
        (Activity.UNCLEAR, RiskLevel.NORMAL),
    ]
    activity, risk = activities[rng.integers(len(activities))]
    latency = float(rng.uniform(0.2, min(3.0, visible_from_t)))
    return make_decision(
        idx,
        visible_from_t - latency,
        activity,
        float(rng.uniform(0.4, 1.0)),
        latency,
        risk=risk,
        backend="ollama",
    )


def _random_event(rng: np.random.Generator, t: float) -> CueEvent:
    cues = list(CueName)
    return CueEvent(
        t=t,
        track_id=0,
        cue=cues[rng.integers(len(cues))],
        active=bool(rng.random() < 0.8),
        value=float(rng.choice([8.0, 15.0])),
    )


def test_fusion_does_not_depend_on_later_input(cfg, make_decision, walk_sequence):
    frames = walk_sequence(int(FUSION_S * FUSION_FPS))
    rng = np.random.default_rng(1)
    decisions = [
        _random_decision(make_decision, rng, i, float(rng.uniform(1.0, FUSION_S)))
        for i in range(12)
    ]
    events = [_random_event(rng, float(rng.uniform(0.0, FUSION_S))) for _ in range(12)]

    def run(decisions, events) -> list[str]:
        states = fuse(
            frames, decisions, events, cfg.fusion, dwell_cue_only_s=cfg.cues.dwell_cue_only_s
        )
        return [s.model_dump_json() for s in states]

    full = run(decisions, events)
    assert any(State.SUSPICIOUS in s or State.ALERT in s for s in full)
    for cut in (0.0, 1.5, 4.0, 7.5, 11.0, 15.0, 19.0):
        rng = np.random.default_rng(int(cut * 10) + 100)
        altered_decisions = [
            d
            if d.visible_from_t <= cut
            else _random_decision(
                make_decision, rng, d.window_idx, float(rng.uniform(cut + 0.01, FUSION_S + 1))
            )
            for d in decisions
        ]
        altered_events = [
            e if e.t <= cut else _random_event(rng, float(rng.uniform(cut + 0.01, FUSION_S)))
            for e in events
        ]
        n = sum(f.t <= cut for f in frames)
        assert run(altered_decisions, altered_events)[:n] == full[:n], f"cut at {cut} s"
