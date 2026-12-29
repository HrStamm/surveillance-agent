"""Decisions and cue events in, one `FrameState` per frame out (spec 8.4).

Strictly causal and event driven: a frame state depends only on what has been handed to the
machine by then. Escalation is evaluated only when a decision or a cue start arrives.
"""

import math
from collections.abc import Sequence

from doorwatch.config import FusionConfig
from doorwatch.schemas import (
    Activity,
    CueEvent,
    CueName,
    FramePerception,
    FrameState,
    RiskLevel,
    State,
    VisibleCue,
    WindowDecision,
)

_EPS = 1e-9  # tolerance for float frame times
_SETTLED = 1e-3  # after ALERT the meter snaps to its target, so it reaches the floor
_ORDER = [State.IDLE, State.NORMAL, State.SUSPICIOUS, State.ALERT]
_RULES_BACKEND = "rules"
_SUSPICIOUS_RISKS = (RiskLevel.SUSPICIOUS, RiskLevel.BREAK_IN)
_ALERT_SIGNALS = (CueName.REPEATED_STRIKES, CueName.HANDS_AT_LOCK)
_BONUS_CUES = frozenset(
    {
        CueName.LOOKING_AROUND,
        CueName.CROUCHING,
        CueName.DWELL,
        CueName.REPEATED_STRIKES,
        CueName.HANDS_AT_LOCK,
        CueName.SNEAKING_GAIT,
    }
)


def _age(decision: WindowDecision) -> tuple[float, int]:
    return decision.t_end, decision.window_idx


class FusionMachine:
    """Feed it every frame in order, with what has arrived since the previous one."""

    def __init__(self, cfg: FusionConfig, *, dwell_cue_only_s: float) -> None:
        self._cfg = cfg
        self._dwell_cue_only_s = dwell_cue_only_s
        self._state = State.IDLE
        self._decisions: list[WindowDecision] = []  # non-transparent, oldest first
        self._cues: dict[tuple[CueName, int | None], float] = {}  # active -> start, oldest first
        self._last_present_t: float | None = None
        self._present = False
        self._episode_start = 0.0
        self._first_person_t: float | None = None
        self._alert_since_t: float | None = None
        self._risk = 0.0
        self._prev_t: float | None = None

    def step(
        self,
        frame: FramePerception,
        new_decisions: Sequence[WindowDecision],
        new_cue_events: Sequence[CueEvent],
    ) -> FrameState:
        t = frame.t
        started = self._apply_cues(new_cue_events)
        self._update_presence(frame)
        if self._present and self._state is State.IDLE:
            self._state = State.NORMAL

        for decision in sorted(new_decisions, key=_age):
            if not self._transparent(decision, frame):
                self._decisions.append(decision)
                self._decisions.sort(key=_age)
                self._on_decision(decision)
        for event in started:
            self._on_cue_start(event)

        if not self._present and self._state is not State.ALERT:
            self._state = State.IDLE
        if self._state is State.ALERT and self._alert_since_t is None:
            self._alert_since_t = t

        shown = self._shown()
        active = self._active_names()
        self._update_risk(t, shown, active)
        return FrameState(
            frame_idx=frame.frame_idx,
            t=t,
            state=self._state,
            activity=shown.output.activity if shown else None,
            confidence=shown.output.confidence if shown and shown.attempts else None,
            risk_score=self._risk,
            active_cues=active,
            visible_cues=list(shown.output.visible_cues) if shown else [],
            alert_since_t=self._alert_since_t,
            analysing=self._analysing(shown),
            first_person_t=self._first_person_t,
            n_persons=len(frame.persons),
        )

    def _apply_cues(self, events: Sequence[CueEvent]) -> list[CueEvent]:
        """Update the active cues and return the start events."""
        for event in events:
            key = (event.cue, event.track_id)
            self._cues.pop(key, None)  # a repeated start moves to the newest end
            if event.active:
                self._cues[key] = event.t
        return [e for e in events if e.active]

    def _update_presence(self, frame: FramePerception) -> None:
        t = frame.t
        if frame.persons and self._first_person_t is None:
            self._first_person_t = t
        was_present = self._present
        if frame.persons or self._cue_active(CueName.MOTION_NO_PERSON):
            self._last_present_t = t
        self._present = (
            self._last_present_t is not None
            and t - self._last_present_t <= self._cfg.idle_after_s + _EPS
        )
        if self._present and not was_present:
            self._episode_start = t

    def _transparent(self, decision: WindowDecision, frame: FramePerception) -> bool:
        activity = decision.output.activity
        return activity is Activity.UNCLEAR or (
            activity is Activity.NO_PERSON and bool(frame.persons)
        )

    def _window(self) -> list[WindowDecision]:
        return self._decisions[-self._cfg.votes_window :]

    def _votes_suspicious(self, d: WindowDecision) -> bool:
        return d.risk in _SUSPICIOUS_RISKS and d.output.confidence >= self._cfg.suspicious_conf

    def _votes_break_in(self, d: WindowDecision) -> bool:
        """The rules backend never votes toward ALERT, whatever the thresholds."""
        return (
            d.backend != _RULES_BACKEND
            and d.risk is RiskLevel.BREAK_IN
            and d.output.confidence >= self._cfg.alert_conf
        )

    def _strong_break_in(self, d: WindowDecision) -> bool:
        return (
            d.backend != _RULES_BACKEND
            and d.risk is RiskLevel.BREAK_IN
            and d.output.confidence >= self._cfg.alert_conf_single
        )

    def _cue_active(self, *names: CueName) -> bool:
        return any(cue in names for cue, _ in self._cues)

    def _crouching_in_entry(self, track_id: int | None) -> bool:
        return (CueName.CROUCHING, track_id) in self._cues and (
            CueName.IN_ENTRY_ZONE,
            track_id,
        ) in self._cues

    def _supporting_cue(self) -> bool:
        return self._cue_active(CueName.LOOKING_AROUND, CueName.DWELL) or any(
            self._crouching_in_entry(track_id) for _, track_id in self._cues
        )

    def _raise_to_suspicious(self) -> None:
        if _ORDER.index(self._state) < _ORDER.index(State.SUSPICIOUS):
            self._state = State.SUSPICIOUS

    def _on_decision(self, decision: WindowDecision) -> None:
        if self._state is State.ALERT:
            return
        cfg = self._cfg
        window = self._window()
        visible = decision.output.visible_cues
        if (
            self._votes_break_in(decision)
            and sum(map(self._votes_break_in, window)) >= cfg.votes_needed
        ):
            self._state = State.ALERT
        elif self._strong_break_in(decision) and (
            self._cue_active(*_ALERT_SIGNALS)
            or (VisibleCue.FACE_COVERED in visible and VisibleCue.TOOL_IN_HAND in visible)
        ):
            self._state = State.ALERT
        elif self._votes_suspicious(decision) and (
            sum(map(self._votes_suspicious, window)) >= cfg.votes_needed or self._supporting_cue()
        ):
            self._raise_to_suspicious()
        elif self._state is State.SUSPICIOUS and self._calmed_down():
            self._state = State.NORMAL  # `step` turns this into IDLE without presence

    def _calmed_down(self) -> bool:
        n = self._cfg.deescalate_normal_votes
        latest = self._decisions[-n:]
        return len(latest) == n and all(
            d.risk is RiskLevel.NORMAL and d.output.confidence >= self._cfg.deescalate_conf
            for d in latest
        )

    def _on_cue_start(self, event: CueEvent) -> None:
        if self._state is State.ALERT:
            return
        cue = event.cue
        if cue in _ALERT_SIGNALS and self._decisions:
            if self._strong_break_in(self._decisions[-1]):
                self._state = State.ALERT
                return
        supports = cue in (CueName.LOOKING_AROUND, CueName.DWELL) or (
            cue in (CueName.CROUCHING, CueName.IN_ENTRY_ZONE)
            and self._crouching_in_entry(event.track_id)
        )
        cue_alone = cue is CueName.REPEATED_STRIKES or (
            cue is CueName.DWELL
            and event.value is not None
            and event.value >= self._dwell_cue_only_s
        )
        if cue_alone or (supports and any(map(self._votes_suspicious, self._window()))):
            self._raise_to_suspicious()

    def _shown(self) -> WindowDecision | None:
        if not self._decisions:
            return None
        newest = self._decisions[-1]
        if self._present and newest.t_end < self._episode_start - _EPS:
            return None
        return newest

    def _analysing(self, shown: WindowDecision | None) -> bool:
        """Still NORMAL with nothing to show yet, or with an escalation awaiting confirmation."""
        return (
            self._present
            and self._state is State.NORMAL
            and (shown is None or shown.risk in _SUSPICIOUS_RISKS)
        )

    def _active_names(self) -> list[CueName]:
        return list(dict.fromkeys(cue for cue, _ in reversed(self._cues)))

    def _risk_target(self, shown: WindowDecision | None, active: list[CueName]) -> float:
        cfg = self._cfg
        target = 0.0
        if shown:
            by_risk = {
                RiskLevel.EMPTY: 0.0,
                RiskLevel.NORMAL: cfg.risk_target_normal,
                RiskLevel.SUSPICIOUS: cfg.risk_target_suspicious,
                RiskLevel.BREAK_IN: cfg.risk_target_break_in,
            }
            target = by_risk[shown.risk] * shown.output.confidence
        target = min(1.0, target + cfg.risk_cue_bonus * len(_BONUS_CUES.intersection(active)))
        low, high = {
            State.IDLE: (0.0, cfg.risk_band_normal_max),
            State.NORMAL: (0.0, cfg.risk_band_normal_max),
            State.SUSPICIOUS: (cfg.risk_band_normal_max, cfg.risk_band_suspicious_max),
            State.ALERT: (cfg.risk_alert_floor, 1.0),
        }[self._state]
        return min(max(target, low), high)

    def _update_risk(self, t: float, shown: WindowDecision | None, active: list[CueName]) -> None:
        target = self._risk_target(shown, active)
        dt = 0.0 if self._prev_t is None else t - self._prev_t
        self._prev_t = t
        eased = self._risk + (target - self._risk) * (
            1.0 - math.exp(-dt / self._cfg.risk_ema_tau_s)
        )
        if self._state is State.ALERT:
            if target - eased < _SETTLED:
                eased = max(eased, target)
            eased = max(eased, self._risk)
        self._risk = min(max(eased, 0.0), 1.0)


def fuse(
    perception: Sequence[FramePerception],
    decisions: Sequence[WindowDecision],
    cue_events: Sequence[CueEvent],
    cfg: FusionConfig,
    *,
    dwell_cue_only_s: float,
) -> list[FrameState]:
    """Run a fresh machine over a clip, handing everything over at the time it became known."""
    machine = FusionMachine(cfg, dwell_cue_only_s=dwell_cue_only_s)
    pending_decisions = sorted(decisions, key=lambda d: d.visible_from_t)
    pending_events = sorted(cue_events, key=lambda e: e.t)  # stable: start stays before end
    states: list[FrameState] = []
    i = j = 0
    for frame in perception:
        first_i, first_j = i, j
        while i < len(pending_decisions) and pending_decisions[i].visible_from_t <= frame.t:
            i += 1
        while j < len(pending_events) and pending_events[j].t <= frame.t:
            j += 1
        states.append(machine.step(frame, pending_decisions[first_i:i], pending_events[first_j:j]))
    return states


def max_state(states: Sequence[FrameState]) -> State:
    return max((s.state for s in states), key=_ORDER.index, default=State.IDLE)


def first_time(states: Sequence[FrameState], state: State) -> float | None:
    """Time of the first frame at or above `state`."""
    rank = _ORDER.index(state)
    return next((s.t for s in states if _ORDER.index(s.state) >= rank), None)
