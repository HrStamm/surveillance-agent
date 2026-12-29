"""Streaming, strictly causal cue detectors: one small state machine per cue (spec 8.2).

Every cue is reported as a start event (`active=True`) and an end event (`active=False`).
Which cues matter for the state is decided by the fusion stage, not here.
"""

from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

from doorwatch.config import CuesConfig
from doorwatch.cues import geometry as g
from doorwatch.cues.features import FeatureExtractor, TrackFeatures
from doorwatch.schemas import CueEvent, CueName, FramePerception, Person

_EPS = 1e-9  # tolerance for float frame times
_CROUCH_BASELINE_S = 1.0  # measurements needed before the hip ratio is trusted; not in CuesConfig


class _Gate:
    """Starts after the condition held for `min_s`, ends after it was not true for `release_s`."""

    def __init__(self, min_s: float, release_s: float) -> None:
        self._min_s = min_s
        self._release_s = release_s
        self._true_since: float | None = None
        self._false_since: float | None = None
        self.active = False

    def update(self, t: float, condition: bool | None) -> bool | None:
        """True when the cue starts now, False when it ends now, else None."""
        if condition:
            self._false_since = None
            if self._true_since is None:
                self._true_since = t
            if not self.active and t - self._true_since >= self._min_s - _EPS:
                self.active = True
                return True
            return None
        self._true_since = None
        if self.active:
            if self._false_since is None:
                self._false_since = t
            if t - self._false_since >= self._release_s - _EPS:
                self.active = False
                return False
        return None


@dataclass
class _Zigzag:
    """Counts direction reversals of a signal that move at least `min_swing` back."""

    min_swing: float
    low: float | None = None
    high: float | None = None
    direction: int = 0
    extreme: float = 0.0

    def update(self, value: float) -> bool:
        if self.direction == 0:
            self.low = value if self.low is None else min(self.low, value)
            self.high = value if self.high is None else max(self.high, value)
            if value > self.low and value - self.low >= self.min_swing:
                self.direction, self.extreme = 1, value
            elif value < self.high and self.high - value >= self.min_swing:
                self.direction, self.extreme = -1, value
            return False
        back = (self.extreme - value) * self.direction
        if back < 0:
            self.extreme = value
        elif back > 0 and back >= self.min_swing:
            self.direction, self.extreme = -self.direction, value
            return True
        return False


class _Track:
    def __init__(self, cfg: CuesConfig) -> None:
        release = cfg.release_s
        self.gates: dict[CueName, _Gate] = {
            CueName.IN_ENTRY_ZONE: _Gate(0.0, release),
            CueName.CROUCHING: _Gate(cfg.crouch_min_s, release),
            CueName.ARM_RAISED: _Gate(cfg.arm_raised_min_s, release),
            CueName.REPEATED_STRIKES: _Gate(0.0, release),
            CueName.LOOKING_AROUND: _Gate(0.0, release),
            CueName.SNEAKING_GAIT: _Gate(cfg.crouch_min_s, release),
            CueName.HANDS_AT_LOCK: _Gate(cfg.hands_at_lock_s, release),
        }
        self.last_seen = 0.0
        self.last_in_entry = False
        self.entry_since = 0.0
        self.dwell_emitted = 0  # thresholds reached during the current stay
        self.first_hip_t: float | None = None
        self.max_hip = 0.0
        self.fast = False
        self.last_strike: float | None = None
        self.strikes: deque[float] = deque()
        self.yaw = _Zigzag(cfg.look_around_min_swing)
        self.reversals: deque[float] = deque()


class CueEngine:
    def __init__(
        self,
        cues_cfg: CuesConfig,
        *,
        min_keypoint_conf: float,
        camera: Literal["static", "moving"],
        entry: Sequence[g.Point] | None = None,
        lock: Sequence[g.Point] | None = None,
        track_end_after_s: float,
    ) -> None:
        self._cfg = cues_cfg
        self._min_conf = min_keypoint_conf
        self._static = camera == "static"
        self._end_after_s = track_end_after_s
        # Zones describe a fixed view, so a moving camera has none.
        self._features = FeatureExtractor(
            min_keypoint_conf,
            entry=entry if self._static else None,
            lock=lock if self._static else None,
        )
        self._tracks: dict[int, _Track] = {}
        self._momentary: dict[tuple[CueName, int], float] = {}  # open momentary cue -> end time
        self._motion = _Gate(0.0, cues_cfg.release_s)

    def step(self, frame: FramePerception) -> list[CueEvent]:
        """The events that become known at this frame."""
        t = frame.t
        events: list[CueEvent] = []
        for key, end_t in list(self._momentary.items()):
            if t >= end_t - _EPS:
                del self._momentary[key]
                events.append(CueEvent(t=t, track_id=key[1], cue=key[0], active=False))

        present: set[int] = set()
        for person, features in zip(frame.persons, self._features.step(frame), strict=True):
            present.add(person.track_id)
            events += self._present(t, person, features)

        for track_id, track in list(self._tracks.items()):
            if track_id in present:
                continue
            if t - track.last_seen > self._end_after_s + _EPS:
                events += self._end_track(t, track_id, track)
            else:
                events += self._absent(t, track_id, track)

        if self._static:
            condition = not frame.persons and frame.motion_score > self._cfg.motion_trigger
            change = self._motion.update(t, condition)
            events += self._event(t, None, CueName.MOTION_NO_PERSON, change)
        return events

    @staticmethod
    def _event(
        t: float,
        track_id: int | None,
        cue: CueName,
        change: bool | None,
        value: float | None = None,
    ) -> list[CueEvent]:
        if change is None:
            return []
        return [CueEvent(t=t, track_id=track_id, cue=cue, active=change, value=value)]

    def _gate(
        self, t: float, track_id: int, track: _Track, cue: CueName, condition: bool | None
    ) -> list[CueEvent]:
        return self._event(t, track_id, cue, track.gates[cue].update(t, condition))

    def _pulse(
        self, t: float, track_id: int, cue: CueName, value: float | None = None
    ) -> list[CueEvent]:
        """A momentary cue. A repeat while it is still open only postpones its end."""
        key = (cue, track_id)
        is_open = key in self._momentary
        self._momentary[key] = t + self._cfg.release_s
        events = [] if is_open else self._event(t, track_id, cue, True, value)
        if self._cfg.release_s == 0:
            del self._momentary[key]
            events += self._event(t, track_id, cue, False)
        return events

    def _entry(
        self, t: float, track_id: int, track: _Track, in_entry: bool | None
    ) -> list[CueEvent]:
        """`in_entry_zone` and the `dwell` thresholds that depend on it."""
        events = self._gate(t, track_id, track, CueName.IN_ENTRY_ZONE, in_entry)
        if events and events[0].active:
            track.entry_since = t
        elif events and track.dwell_emitted:
            track.dwell_emitted = 0
            events += self._event(t, track_id, CueName.DWELL, False)
        if in_entry and track.gates[CueName.IN_ENTRY_ZONE].active:
            thresholds = (self._cfg.dwell_suspicious_s, self._cfg.dwell_cue_only_s)
            for threshold in thresholds[track.dwell_emitted :]:
                if t - track.entry_since < threshold - _EPS:
                    break
                track.dwell_emitted += 1
                events += self._event(t, track_id, CueName.DWELL, True, threshold)
        return events

    def _windows(self, t: float, track_id: int, track: _Track) -> list[CueEvent]:
        """Cues about how often something happened lately."""
        cfg = self._cfg
        while track.strikes and t - track.strikes[0] > cfg.repeated_strikes_window_s + _EPS:
            track.strikes.popleft()
        while track.reversals and t - track.reversals[0] > cfg.look_around_window_s + _EPS:
            track.reversals.popleft()
        return self._gate(
            t,
            track_id,
            track,
            CueName.REPEATED_STRIKES,
            len(track.strikes) >= cfg.repeated_strikes_n,
        ) + self._gate(
            t,
            track_id,
            track,
            CueName.LOOKING_AROUND,
            len(track.reversals) >= cfg.look_around_reversals,
        )

    def _crouched(self, track: _Track, f: TrackFeatures) -> bool:
        cfg = self._cfg
        knees = (f.knee_angle_l, f.knee_angle_r)
        bent = all(a is not None and a < cfg.crouch_knee_angle_deg for a in knees)
        low = False
        if f.hip_height_norm is not None:
            if not f.held:
                if track.first_hip_t is None:
                    track.first_hip_t = f.t
                track.max_hip = max(track.max_hip, f.hip_height_norm)
            low = (
                track.first_hip_t is not None
                and f.t - track.first_hip_t >= _CROUCH_BASELINE_S - _EPS
                and f.hip_height_norm < cfg.crouch_hip_ratio * track.max_hip
            )
        return bent or low

    def _arm_raised(self, person: Person) -> bool:
        for wrist_i, shoulder_i in ((g.L_WRIST, g.L_SHOULDER), (g.R_WRIST, g.R_SHOULDER)):
            wrist = g.visible(person.kpts, wrist_i, self._min_conf)
            shoulder = g.visible(person.kpts, shoulder_i, self._min_conf)
            if wrist is not None and shoulder is not None and wrist[1] < shoulder[1]:
                return True
        return False

    def _present(self, t: float, person: Person, f: TrackFeatures) -> list[CueEvent]:
        cfg = self._cfg
        track_id = f.track_id
        track = self._tracks.get(track_id)
        if track is None:
            track = self._tracks[track_id] = _Track(cfg)
        track.last_seen = t
        track.last_in_entry = bool(f.in_entry)
        events = self._entry(t, track_id, track, f.in_entry)

        crouched = self._crouched(track, f)
        events += self._gate(t, track_id, track, CueName.CROUCHING, crouched)
        events += self._gate(t, track_id, track, CueName.ARM_RAISED, self._arm_raised(person))
        events += self._gate(t, track_id, track, CueName.HANDS_AT_LOCK, f.wrist_in_lock)
        if self._static:
            moving = f.body_speed is not None and f.body_speed >= cfg.sneak_min_speed_torso_per_s
            events += self._gate(t, track_id, track, CueName.SNEAKING_GAIT, crouched and moving)

        if not f.held:
            speed = f.max_limb_speed
            fast = speed is not None and speed > cfg.strike_speed_torso_per_s
            rising = fast and not track.fast
            track.fast = fast
            rested = (
                track.last_strike is None or t - track.last_strike >= cfg.strike_refractory_s - _EPS
            )
            if rising and rested:
                track.last_strike = t
                track.strikes.append(t)
                events += self._pulse(t, track_id, CueName.STRIKE_MOTION, speed)
            if f.yaw is not None and track.yaw.update(f.yaw):
                track.reversals.append(t)
        return events + self._windows(t, track_id, track)

    def _absent(self, t: float, track_id: int, track: _Track) -> list[CueEvent]:
        """A track that is missing but not yet over: every per-frame condition is unknown."""
        events = self._entry(t, track_id, track, None)
        for cue in (
            CueName.CROUCHING,
            CueName.ARM_RAISED,
            CueName.HANDS_AT_LOCK,
            CueName.SNEAKING_GAIT,
        ):
            events += self._gate(t, track_id, track, cue, None)
        return events + self._windows(t, track_id, track)

    def _end_track(self, t: float, track_id: int, track: _Track) -> list[CueEvent]:
        events: list[CueEvent] = []
        for cue, gate in track.gates.items():
            if gate.active:
                events += self._event(t, track_id, cue, False)
        if track.dwell_emitted:
            events += self._event(t, track_id, CueName.DWELL, False)
        if self._momentary.pop((CueName.STRIKE_MOTION, track_id), None) is not None:
            events += self._event(t, track_id, CueName.STRIKE_MOTION, False)
        if track.last_in_entry:
            events += self._pulse(t, track_id, CueName.LEFT_THROUGH_ENTRY)
        del self._tracks[track_id]
        self._features.forget(track_id)
        return events


def compute_cues(
    frames: Iterable[FramePerception],
    cues_cfg: CuesConfig,
    *,
    min_keypoint_conf: float,
    camera: Literal["static", "moving"],
    entry: Sequence[g.Point] | None = None,
    lock: Sequence[g.Point] | None = None,
    track_end_after_s: float,
) -> list[CueEvent]:
    """Run a fresh engine over a whole sequence."""
    engine = CueEngine(
        cues_cfg,
        min_keypoint_conf=min_keypoint_conf,
        camera=camera,
        entry=entry,
        lock=lock,
        track_end_after_s=track_end_after_s,
    )
    return [event for frame in frames for event in engine.step(frame)]


def active_cues_at(events: Iterable[CueEvent], t: float) -> list[tuple[CueName, int | None]]:
    """The (cue, track) pairs active at `t`, from events up to `t` in any order."""
    active: dict[tuple[CueName, int | None], None] = {}
    # At equal times a start sorts before its end (only possible with release_s == 0).
    for event in sorted((e for e in events if e.t <= t), key=lambda e: (e.t, not e.active)):
        if event.active:
            active[(event.cue, event.track_id)] = None
        else:
            active.pop((event.cue, event.track_id), None)
    return list(active)
