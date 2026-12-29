"""Spec 8.4: state transitions on hand-written decision lists and cue events."""

import pytest

from doorwatch.config import apply_overrides
from doorwatch.fusion.state_machine import first_time, fuse, max_state
from doorwatch.schemas import (
    Activity,
    CueEvent,
    CueName,
    FramePerception,
    RiskLevel,
    State,
    VisibleCue,
)

FPS = 30.0


def _empty(start: int, stop: int) -> list[FramePerception]:
    return [
        FramePerception(frame_idx=i, t=i / FPS, persons=[], motion_score=0.0)
        for i in range(start, stop)
    ]


@pytest.fixture
def decide(make_decision):
    """A decision that becomes visible at `at`, from a model backend unless told otherwise."""
    kinds = {
        "normal": (Activity.WAITING, RiskLevel.NORMAL),
        "suspicious": (Activity.LOITERING, RiskLevel.SUSPICIOUS),
        "break_in": (Activity.FORCING_DOOR, RiskLevel.BREAK_IN),
        "unclear": (Activity.UNCLEAR, RiskLevel.NORMAL),
        "no_person": (Activity.NO_PERSON, RiskLevel.EMPTY),
    }

    def _make(at, kind, confidence=0.7, visible_cues=(), backend="ollama", latency_s=1.0):
        activity, risk = kinds[kind]
        return make_decision(
            round(at * 100),
            at - latency_s,
            activity,
            confidence,
            latency_s,
            visible_cues,
            risk=risk,
            backend=backend,
        )

    return _make


@pytest.fixture
def run(cfg, walk_sequence):
    """Fuse a clip of `seconds` with one person in every frame, unless frames are given."""

    def _run(decisions=(), events=(), seconds=10.0, frames=None, overrides=None):
        config = apply_overrides(cfg, overrides or {})
        if frames is None:
            frames = walk_sequence(int(seconds * FPS))
        return fuse(
            frames,
            list(decisions),
            list(events),
            config.fusion,
            dwell_cue_only_s=config.cues.dwell_cue_only_s,
        )

    return _run


def _cue(t, cue, value=None, track_id=0, active=True):
    return CueEvent(t=t, track_id=track_id, cue=cue, active=active, value=value)


def _at(states, t):
    """The first frame state with time >= t."""
    return next(s for s in states if s.t >= t)


def test_nobody_is_idle(run):
    states = run(frames=_empty(0, 90))
    assert {s.state for s in states} == {State.IDLE}
    assert not any(s.analysing for s in states)


def test_analysing_until_first_decision(run, decide, walk_sequence):
    walk = walk_sequence(150)
    frames = _empty(0, 30) + [
        f.model_copy(update={"frame_idx": i, "t": i / FPS}) for i, f in enumerate(walk, start=30)
    ]
    states = run([decide(3.0, "normal")], frames=frames)
    assert _at(states, 0.5).state is State.IDLE
    before = _at(states, 2.0)
    assert (before.state, before.analysing, before.activity) == (State.NORMAL, True, None)
    after = _at(states, 3.0)
    assert (after.analysing, after.activity, after.confidence) == (False, Activity.WAITING, 0.7)


def test_latency_is_honoured(run, make_decision):
    decision = make_decision(0, 2.0, Activity.WAITING, latency_s=1.5, risk=RiskLevel.NORMAL)
    states = run([decision])
    assert states[104].activity is None
    assert states[105].t == 3.5
    assert states[105].activity is Activity.WAITING


def test_two_suspicious_votes(run, decide):
    assert max_state(run([decide(2.0, "suspicious")])) is State.NORMAL
    states = run([decide(2.0, "suspicious"), decide(3.0, "suspicious")])
    assert first_time(states, State.SUSPICIOUS) == 3.0
    pending, confirmed = _at(states, 2.0), _at(states, 3.0)
    assert (pending.state, pending.analysing) == (State.NORMAL, True)
    assert pending.activity is Activity.LOITERING
    assert (confirmed.state, confirmed.analysing) == (State.SUSPICIOUS, False)


def test_normal_decision_ends_analysing(run, decide):
    state = run([decide(2.0, "normal")])[-1]
    assert (state.state, state.analysing) == (State.NORMAL, False)


def test_cue_only_suspicious_is_not_analysing(run):
    state = run(events=[_cue(2.0, CueName.REPEATED_STRIKES)])[-1]
    assert (state.state, state.analysing, state.activity) == (State.SUSPICIOUS, False, None)


def test_rule_decision_has_no_confidence(run, decide):
    rule = decide(1.0, "no_person", 1.0, backend="rule").model_copy(update={"attempts": 0})
    state = run([rule], frames=_empty(0, 60))[-1]
    assert (state.activity, state.confidence) == (Activity.NO_PERSON, None)


@pytest.mark.parametrize(("cue_t", "decision_t", "expected"), [(1.0, 3.0, 3.0), (4.0, 2.0, 4.0)])
def test_one_vote_plus_looking_around(run, decide, cue_t, decision_t, expected):
    states = run([decide(decision_t, "suspicious")], [_cue(cue_t, CueName.LOOKING_AROUND)])
    assert first_time(states, State.SUSPICIOUS) == expected


def test_crouching_needs_entry_zone_on_same_track(run, decide):
    decisions = [decide(3.0, "suspicious")]
    crouch = _cue(1.0, CueName.CROUCHING)
    assert max_state(run(decisions, [crouch])) is State.NORMAL
    other = _cue(1.0, CueName.IN_ENTRY_ZONE, track_id=1)
    assert max_state(run(decisions, [crouch, other])) is State.NORMAL
    same = _cue(1.0, CueName.IN_ENTRY_ZONE)
    assert first_time(run(decisions, [crouch, same]), State.SUSPICIOUS) == 3.0
    later = _cue(5.0, CueName.IN_ENTRY_ZONE)
    assert first_time(run(decisions, [crouch, later]), State.SUSPICIOUS) == 5.0


def test_cues_alone(run):
    assert max_state(run(events=[_cue(2.0, CueName.DWELL, 15.0)])) is State.SUSPICIOUS
    assert max_state(run(events=[_cue(2.0, CueName.DWELL, 8.0)])) is State.NORMAL
    strikes = [_cue(2.0, CueName.REPEATED_STRIKES), _cue(3.0, CueName.HANDS_AT_LOCK)]
    assert max_state(run(events=strikes)) is State.SUSPICIOUS


def test_two_break_ins_latch_alert(run, decide):
    decisions = [decide(2.0, "break_in"), decide(3.0, "break_in")]
    decisions += [decide(t, "normal", 0.9) for t in (4.0, 5.0, 6.0, 7.0)]
    states = run(decisions, seconds=12.0)
    assert first_time(states, State.ALERT) == 3.0
    after = [s for s in states if s.t >= 3.0]
    assert {s.state for s in after} == {State.ALERT}
    assert {s.alert_since_t for s in after} == {3.0}
    assert not any(s.analysing for s in after)
    scores = [s.risk_score for s in after]
    assert scores == sorted(scores)
    assert scores[-1] >= 0.9


@pytest.mark.parametrize(
    ("events", "visible", "expected"),
    [
        ([], (), State.NORMAL),
        ([_cue(1.0, CueName.HANDS_AT_LOCK)], (), State.ALERT),
        ([_cue(4.0, CueName.HANDS_AT_LOCK)], (), State.ALERT),
        ([], (VisibleCue.FACE_COVERED, VisibleCue.TOOL_IN_HAND), State.ALERT),
        ([], (VisibleCue.FACE_COVERED,), State.NORMAL),
        ([], (VisibleCue.TOOL_IN_HAND,), State.NORMAL),
    ],
)
def test_single_break_in(run, decide, events, visible, expected):
    states = run([decide(2.0, "break_in", 0.85, visible)], events)
    assert max_state(states) is expected


def test_weak_break_in_does_not_vote(run, decide):
    states = run([decide(t, "break_in", 0.5) for t in (2.0, 3.0, 4.0)])
    assert max_state(states) is State.NORMAL


@pytest.mark.parametrize("overrides", [{}, {"fusion.alert_conf": 0.1}])
def test_rules_backend_never_alerts(run, decide, overrides):
    decisions = [decide(t, "break_in", 0.9, backend="rules") for t in (2.0, 3.0)]
    events = [_cue(4.0, CueName.HANDS_AT_LOCK)]
    states = run(decisions, events, overrides=overrides)
    assert max_state(states) is State.SUSPICIOUS


@pytest.mark.parametrize(
    ("tail", "expected"),
    [
        ([("normal", 0.7), ("unclear", 0.0), ("normal", 0.7), ("normal", 0.7)], State.NORMAL),
        ([("normal", 0.7), ("normal", 0.7)], State.SUSPICIOUS),
        ([("normal", 0.7), ("normal", 0.5), ("normal", 0.7), ("normal", 0.7)], State.SUSPICIOUS),
    ],
)
def test_deescalation(run, decide, tail, expected):
    decisions = [decide(1.0, "suspicious"), decide(2.0, "suspicious")]
    decisions += [decide(3.0 + i, kind, conf) for i, (kind, conf) in enumerate(tail)]
    assert run(decisions)[-1].state is expected


def test_unclear_is_transparent(run, decide):
    states = run([decide(2.0, "suspicious"), decide(3.0, "unclear", 0.99)])
    assert states[-1].state is State.NORMAL
    assert states[-1].activity is Activity.LOITERING
    states = run([decide(1.0, "suspicious"), decide(2.0, "suspicious"), decide(3.0, "unclear")])
    assert states[-1].state is State.SUSPICIOUS
    assert states[-1].activity is Activity.LOITERING


def _leaving(walk_sequence):
    return walk_sequence(90) + _empty(90, 210)  # last person frame at 89 / 30 s


def test_idle_after_person_leaves(run, walk_sequence, cfg):
    states = run(frames=_leaving(walk_sequence))
    gone = 89 / FPS + cfg.fusion.idle_after_s
    assert all(s.state is State.NORMAL for s in states if s.t <= gone + 1e-6)
    assert all(s.state is State.IDLE for s in states if s.t > gone + 1e-6)


def test_alert_survives_leaving(run, decide, walk_sequence):
    decisions = [decide(1.0, "break_in"), decide(2.0, "break_in")]
    assert run(decisions, frames=_leaving(walk_sequence))[-1].state is State.ALERT


def test_no_person_decisions(run, decide, walk_sequence):
    states = run([decide(2.0, "normal"), decide(2.5, "no_person", 1.0)])
    assert states[-1].activity is Activity.WAITING
    decisions = [decide(2.0, "normal"), decide(5.0, "no_person", 1.0, backend="rules")]
    states = run(decisions, frames=_leaving(walk_sequence))
    assert _at(states, 4.5).activity is Activity.WAITING
    assert _at(states, 5.0).activity is Activity.NO_PERSON


def test_new_episode_analyses_again(run, decide, walk_sequence):
    back = [
        f.model_copy(update={"frame_idx": i, "t": i / FPS})
        for i, f in enumerate(walk_sequence(60), start=210)
    ]
    states = run([decide(2.0, "normal")], frames=_leaving(walk_sequence) + back)
    assert (states[-1].activity, states[-1].analysing) == (None, True)


def test_motion_without_person_is_presence(run):
    events = [_cue(1.0, CueName.MOTION_NO_PERSON, track_id=None)]
    states = run(events=events, frames=_empty(0, 90))
    assert _at(states, 0.5).state is State.IDLE
    assert (states[-1].state, states[-1].analysing) == (State.NORMAL, True)


def test_risk_score_bands_and_easing(run, decide, walk_sequence, cfg):
    decisions = [decide(t, "suspicious", 1.0) for t in (2.0, 3.0)]
    decisions += [decide(t, "normal", 1.0) for t in (5.0, 6.0, 7.0)]
    decisions += [decide(t, "break_in", 1.0) for t in (9.0, 10.0)]
    states = run(decisions, [_cue(3.5, CueName.LOOKING_AROUND)], seconds=14.0)
    assert {s.state for s in states} == {State.NORMAL, State.SUSPICIOUS, State.ALERT}
    normal_max, suspicious_max = 0.33, 0.66
    bands = {
        State.NORMAL: (0.0, normal_max),
        State.SUSPICIOUS: (normal_max, suspicious_max),
        State.ALERT: (cfg.fusion.risk_alert_floor, 1.0),
    }
    previous = 0.0
    for s in states:
        low, high = bands[s.state]

        def distance(value, low=low, high=high):
            return max(low - value, value - high, 0.0)

        assert 0.0 <= s.risk_score <= 1.0
        assert distance(s.risk_score) <= distance(previous) + 1e-9
        assert abs(s.risk_score - previous) < 0.06
        previous = s.risk_score
    assert _at(states, 4.9).risk_score == pytest.approx(suspicious_max, abs=0.05)
    assert _at(states, 8.9).risk_score < normal_max
    assert states[-1].risk_score > 0.99


def test_active_cues_and_first_person(run, walk_sequence):
    events = [
        _cue(1.0, CueName.CROUCHING),
        _cue(2.0, CueName.LOOKING_AROUND),
        _cue(3.0, CueName.CROUCHING, track_id=1),
        _cue(4.0, CueName.CROUCHING, track_id=1, active=False),
        _cue(5.0, CueName.CROUCHING, active=False),
    ]
    states = run(events=events)
    assert _at(states, 2.0).active_cues == [CueName.LOOKING_AROUND, CueName.CROUCHING]
    assert _at(states, 3.0).active_cues == [CueName.CROUCHING, CueName.LOOKING_AROUND]
    assert _at(states, 4.0).active_cues == [CueName.LOOKING_AROUND, CueName.CROUCHING]
    assert _at(states, 5.0).active_cues == [CueName.LOOKING_AROUND]

    walk = [
        f.model_copy(update={"frame_idx": i, "t": i / FPS})
        for i, f in enumerate(walk_sequence(30), start=30)
    ]
    states = run(frames=_empty(0, 30) + walk)
    assert [states[0].first_person_t, states[30].first_person_t] == [None, 1.0]
    assert [states[-1].first_person_t, states[-1].n_persons] == [1.0, 1]


def test_decision_after_last_frame_is_never_seen(run, decide):
    assert run([decide(20.0, "break_in", 0.95)]) == run()


def test_max_state_and_first_time(run, decide):
    states = run([decide(2.0, "break_in"), decide(3.0, "break_in")])
    assert max_state(states) is State.ALERT
    assert max_state([]) is State.IDLE
    assert first_time(states, State.NORMAL) == 0.0
    assert first_time(states, State.SUSPICIOUS) == 3.0
    assert first_time(run(), State.ALERT) is None
