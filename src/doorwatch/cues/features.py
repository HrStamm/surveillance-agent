"""Per-track features from pose frames. Strictly causal: state only ever holds the past."""

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from statistics import median

from doorwatch.cues import geometry as g
from doorwatch.schemas import FramePerception, Person

# Neither window is in CuesConfig.
TORSO_WINDOW_S = 1.0  # median window, so that one bad frame cannot distort the normalisation
BODY_SPEED_WINDOW_S = 0.5  # causal averaging window for the body speed

LIMBS: dict[str, int] = {
    "left_wrist": g.L_WRIST,
    "right_wrist": g.R_WRIST,
    "left_ankle": g.L_ANKLE,
    "right_ankle": g.R_ANKLE,
}


@dataclass(frozen=True)
class TrackFeatures:
    track_id: int
    t: float
    torso_len: float | None
    knee_angle_l: float | None
    knee_angle_r: float | None
    hip_height_norm: float | None
    limb_speed: dict[str, float | None]  # torso lengths per second, relative to the mid-hip
    max_limb_speed: float | None
    body_speed: float | None
    yaw: float | None
    foot_point: g.Point
    in_entry: bool | None
    wrist_in_lock: bool | None
    held: bool


@dataclass
class _Memory:
    prev: tuple[float, Person] | None = None  # last real (not held) pose and its time
    torso: float | None = None
    torso_history: deque[tuple[float, float]] = field(default_factory=deque)
    steps: deque[tuple[float, float, float, float]] = field(default_factory=deque)  # t, dt, dx, dy


def _box_centre(person: Person) -> g.Point:
    x1, y1, x2, y2 = person.box_xyxy
    return ((x1 + x2) / 2, (y1 + y2) / 2)


class FeatureExtractor:
    def __init__(
        self,
        min_keypoint_conf: float,
        entry: Sequence[g.Point] | None = None,
        lock: Sequence[g.Point] | None = None,
    ) -> None:
        self._min_conf = min_keypoint_conf
        self._entry = entry
        self._lock = lock
        self._tracks: dict[int, _Memory] = {}

    def step(self, frame: FramePerception) -> list[TrackFeatures]:
        return [self._person(frame.t, person) for person in frame.persons]

    def forget(self, track_id: int) -> None:
        self._tracks.pop(track_id, None)

    def _person(self, t: float, person: Person) -> TrackFeatures:
        memory = self._tracks.setdefault(person.track_id, _Memory())
        conf, kpts = self._min_conf, person.kpts
        held = person.held > 0

        if not held:
            measured = g.torso_length(kpts, conf)
            if measured is not None:
                history = memory.torso_history
                history.append((t, measured))
                while history[0][0] <= t - TORSO_WINDOW_S:
                    history.popleft()
                memory.torso = median(length for _, length in history)

        limb_speed: dict[str, float | None] = dict.fromkeys(LIMBS)
        body_speed = None
        if not held:
            if memory.prev is not None and memory.torso:
                prev_t, prev = memory.prev
                limb_speed, body_speed = self._speeds(memory, prev_t, prev, t, person)
            memory.prev = (t, person)

        foot = g.foot_point(person, conf)
        in_entry = None if self._entry is None else g.point_in_polygon(foot, self._entry)
        wrist_in_lock = None
        if self._lock is not None:
            wrists = (g.visible(kpts, i, conf) for i in (g.L_WRIST, g.R_WRIST))
            wrist_in_lock = any(w is not None and g.point_in_polygon(w, self._lock) for w in wrists)
        knee_l, knee_r = g.knee_angles(kpts, conf)

        return TrackFeatures(
            track_id=person.track_id,
            t=t,
            torso_len=memory.torso,
            knee_angle_l=knee_l,
            knee_angle_r=knee_r,
            hip_height_norm=g.hip_height_norm(kpts, conf, memory.torso),
            limb_speed=limb_speed,
            max_limb_speed=max((s for s in limb_speed.values() if s is not None), default=None),
            body_speed=body_speed,
            yaw=g.yaw_proxy(kpts, conf),
            foot_point=foot,
            in_entry=in_entry,
            wrist_in_lock=wrist_in_lock,
            held=held,
        )

    def _speeds(
        self, memory: _Memory, prev_t: float, prev: Person, t: float, person: Person
    ) -> tuple[dict[str, float | None], float | None]:
        conf, torso, dt = self._min_conf, memory.torso, t - prev_t

        def moved(index: int) -> g.Point | None:
            a, b = g.visible(prev.kpts, index, conf), g.visible(person.kpts, index, conf)
            return None if a is None or b is None else (b[0] - a[0], b[1] - a[1])

        # Only hips seen in both frames: switching between one and two hips is not motion.
        hips = [d for d in (moved(g.L_HIP), moved(g.R_HIP)) if d is not None]
        hip = None
        if hips:
            hip = (sum(d[0] for d in hips) / len(hips), sum(d[1] for d in hips) / len(hips))

        limbs: dict[str, float | None] = {}
        for name, index in LIMBS.items():
            d = moved(index)
            limbs[name] = None if d is None or hip is None else g.distance(d, hip) / dt / torso

        if hip is None:
            (ax, ay), (bx, by) = _box_centre(prev), _box_centre(person)
            step = (bx - ax, by - ay)
        else:
            step = hip
        memory.steps.append((t, dt, *step))
        while memory.steps[0][0] <= t - BODY_SPEED_WINDOW_S:
            memory.steps.popleft()
        # Net displacement over the window, so that keypoint jitter cancels out.
        span = sum(s[1] for s in memory.steps)
        net = (sum(s[2] for s in memory.steps), sum(s[3] for s in memory.steps))
        return limbs, g.distance((0.0, 0.0), net) / span / torso
