"""Cue engine on synthetic COCO17 figures. Figures are 200 px tall (torso 62 px), 10 fps."""

import random

import pytest

from doorwatch.config import load_config
from doorwatch.cues import geometry as g
from doorwatch.cues.detectors import CueEngine, active_cues_at, compute_cues
from doorwatch.cues.features import FeatureExtractor
from doorwatch.schemas import CueEvent, CueName, FramePerception, Person

FPS = 10.0
H = 200.0
FOOT_Y = 400.0
ENTRY = [(200.0, 350.0), (400.0, 350.0), (400.0, 450.0), (200.0, 450.0)]
LOCK = [(360.0, 280.0), (400.0, 280.0), (400.0, 320.0), (360.0, 320.0)]


@pytest.fixture
def pose(standing_kpts, make_person):
    """Build a posed person; offsets are in fractions of body height, `up` from the feet."""

    def _make(
        cx=100.0,
        *,
        crouch=None,  # "knees" (bent) or "hips" (straight legs, hips low)
        arm_up=False,
        wrist_dx=0.0,
        yaw=0.0,
        wrist_at=None,
        held=0,
        track_id=0,
    ) -> Person:
        kpts = standing_kpts(cx, FOOT_Y, H)

        def put(index, dx, up):
            kpts[index] = (cx + dx * H, FOOT_Y - up * H, 0.9)

        if crouch:
            for i in range(g.L_HIP + 1):  # head, arms and left hip
                x, y, c = kpts[i]
                kpts[i] = (x, y + 0.28 * H, c)
            x, y, c = kpts[g.R_HIP]
            kpts[g.R_HIP] = (x, y + 0.28 * H, c)
            for side, knee, ankle in ((1, g.L_KNEE, g.L_ANKLE), (-1, g.R_KNEE, g.R_ANKLE)):
                if crouch == "knees":
                    put(knee, side * 0.26, 0.20)
                else:
                    put(knee, side * 0.08, 0.12)
                put(ankle, side * 0.08, 0.02)
        if arm_up:
            put(g.L_WRIST, 0.16, 0.95)
        if wrist_dx:
            x, y, c = kpts[g.R_WRIST]
            kpts[g.R_WRIST] = (x + wrist_dx * H, y, c)
        if wrist_at:
            kpts[g.L_WRIST] = (*wrist_at, 0.9)
        x, y, c = kpts[g.NOSE]
        kpts[g.NOSE] = (cx + yaw * 0.08 * H, y, c)
        person = make_person(track_id, kpts)
        return person.model_copy(update={"held": held})

    return _make


def seq(persons, motion=0.0, start=0) -> list[FramePerception]:
    """One frame per item; an item is a Person, a list of them or None."""
    frames = []
    for i, item in enumerate(persons, start):
        people = [] if item is None else item if isinstance(item, list) else [item]
        frames.append(FramePerception(frame_idx=i, t=i / FPS, persons=people, motion_score=motion))
    return frames


@pytest.fixture
def run(cfg):
    def _run(
        frames, camera="static", entry=ENTRY, lock=LOCK, end_after=1.0, median=None
    ) -> list[CueEvent]:
        update = {} if median is None else {"speed_median_frames": median}
        return compute_cues(
            frames,
            cfg.cues.model_copy(update=update),
            min_keypoint_conf=cfg.perception.min_keypoint_conf,
            camera=camera,
            entry=entry,
            lock=lock,
            track_end_after_s=end_after,
        )

    return _run


def of(events, cue) -> list[tuple[float, bool]]:
    return [(round(e.t, 2), e.active) for e in events if e.cue == cue]


def starts(events, cue) -> int:
    return sum(1 for _, active in of(events, cue) if active)


# --- geometry ---------------------------------------------------------------


def test_point_in_polygon_including_concave():
    square = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert g.point_in_polygon((5, 5), square)
    assert not g.point_in_polygon((15, 5), square)
    u_shape = [(0, 0), (10, 0), (10, 10), (7, 10), (7, 3), (3, 3), (3, 10), (0, 10)]
    assert g.point_in_polygon((1, 8), u_shape)
    assert not g.point_in_polygon((5, 8), u_shape)


def test_angles_distances_and_torso_fallback(pose):
    assert g.angle_deg((0, 1), (0, 0), (1, 0)) == pytest.approx(90.0)
    assert g.angle_deg((0, 0), (0, 0), (1, 0)) is None
    kpts = list(pose().kpts)
    assert g.torso_length(kpts, 0.3) == pytest.approx(0.31 * H)
    kpts[g.R_SHOULDER] = (0.0, 0.0, 0.0)
    assert g.torso_length(kpts, 0.3) == pytest.approx(((0.04**2 + 0.31**2) ** 0.5) * H)
    kpts[g.L_HIP] = (0.0, 0.0, 0.0)
    assert g.torso_length(kpts, 0.3) is None


def test_yaw_and_foot_point(pose):
    assert g.yaw_proxy(pose(yaw=0.5).kpts, 0.3) == pytest.approx(0.5)
    assert g.yaw_proxy(pose(yaw=9).kpts, 0.3) == 2.0
    person = pose()
    assert g.foot_point(person, 0.3) == pytest.approx((100.0, FOOT_Y - 0.02 * H))
    assert g.foot_point(person, 0.95)[1] == person.box_xyxy[3]


def test_features_zones_are_unknown_without_polygons(pose, cfg):
    frame = seq([pose(300.0)])[0]
    (bare,) = FeatureExtractor(0.3, cfg.cues).step(frame)
    assert bare.in_entry is None and bare.wrist_in_lock is None
    (zoned,) = FeatureExtractor(0.3, cfg.cues, entry=ENTRY, lock=LOCK).step(frame)
    assert zoned.in_entry is True and zoned.wrist_in_lock is False


# --- cues -------------------------------------------------------------------


def test_in_entry_zone_starts_and_ends_after_release(pose, run):
    frames = seq([pose(100.0)] * 5 + [pose(300.0)] * 10 + [pose(100.0)] * 10)
    events = run(frames)
    assert of(events, CueName.IN_ENTRY_ZONE) == [(0.5, True), (2.0, False)]
    assert of(run(frames, entry=None), CueName.IN_ENTRY_ZONE) == []


def test_dwell_at_both_thresholds_and_end(pose, run):
    events = run(seq([pose(300.0)] * 160 + [pose(100.0)] * 10))
    dwell = [(round(e.t, 2), e.active, e.value) for e in events if e.cue == CueName.DWELL]
    assert dwell == [(8.0, True, 8.0), (15.0, True, 15.0), (16.5, False, None)]
    assert of(run(seq([pose(300.0)] * 70)), CueName.DWELL) == []


@pytest.mark.parametrize("kind", ["knees", "hips"])
def test_crouching_by_knee_angle_and_hip_ratio(pose, run, kind):
    events = run(seq([pose()] * 15 + [pose(crouch=kind)] * 10 + [pose()] * 10))
    assert of(events, CueName.CROUCHING) == [(2.0, True), (3.0, False)]
    dip = run(seq([pose()] * 15 + [pose(crouch=kind)] * 4 + [pose()] * 10))
    assert of(dip, CueName.CROUCHING) == []


def test_hip_ratio_needs_one_second_of_history(pose, run):
    events = run(seq([pose()] * 2 + [pose(crouch="hips")] * 7))
    assert of(events, CueName.CROUCHING) == []


def test_arm_raised_needs_minimum_time(pose, run):
    events = run(seq([pose()] * 3 + [pose(arm_up=True)] * 6))
    assert of(events, CueName.ARM_RAISED) == [(0.6, True)]
    assert of(run(seq([pose(arm_up=True)] * 3 + [pose()] * 5)), CueName.ARM_RAISED) == []


def swings(pose, n, at, **kwargs):
    """From each index in `at` the right wrist swings out and back for four frames."""

    def dx(i):
        return 0.3 if any(k <= i < k + 4 and (i - k) % 2 == 0 for k in at) else 0.0

    return [pose(wrist_dx=dx(i), **kwargs) for i in range(n)]


def test_strike_motion_from_wrist_swing_not_from_walking(pose, run):
    events = run(seq(swings(pose, 20, [5])))
    assert of(events, CueName.STRIKE_MOTION) == [(0.6, True), (1.1, False)]
    value = next(e.value for e in events if e.cue == CueName.STRIKE_MOTION and e.active)
    assert value == pytest.approx(0.3 * H / 0.1 / (0.31 * H))
    walking = run(seq([pose(50.0 + 40.0 * i) for i in range(30)]))
    assert of(walking, CueName.STRIKE_MOTION) == []


@pytest.mark.parametrize("spike_at", [2, 8])  # while the window fills, and once it is full
def test_one_frame_spike_needs_median_of_one(pose, run, spike_at):
    # A wrist that jumps about 30 torso lengths per second for one frame and stays there.
    frames = seq([pose()] * spike_at + [pose(wrist_dx=0.93)] * 8)
    assert of(run(frames), CueName.STRIKE_MOTION) == []
    assert starts(run(frames, median=1), CueName.STRIKE_MOTION) == 1


def test_speed_window_is_cleared_after_a_long_gap(pose):
    cfg = load_config()
    extractor = FeatureExtractor(0.3, cfg.cues)
    blind = pose()
    kpts = list(blind.kpts)
    kpts[g.R_WRIST] = (0.0, 0.0, 0.0)
    blind = blind.model_copy(update={"kpts": kpts})
    frames = seq(swings(pose, 8, [1]) + [blind] * 6 + [pose()] * 5)
    speeds = [extractor.step(f)[0].limb_speed["right_wrist"] for f in frames]
    assert speeds[5] is not None
    assert speeds[8:17] == [None] * 9  # unseen, then refilling the window from empty
    assert speeds[17] == 0.0


def test_strike_refractory(pose, run):
    # Single-sample swings at 0.5 s and 0.7 s: the second is within 0.3 s and not counted.
    frames = seq([pose(wrist_dx=0.3 * (i in (5, 7))) for i in range(20)])
    assert starts(run(frames, median=1), CueName.STRIKE_MOTION) == 1
    assert starts(run(frames, median=1), CueName.REPEATED_STRIKES) == 0


def test_repeated_strikes_only_inside_window(pose, run):
    close = run(seq(swings(pose, 60, [5, 15])))
    assert of(close, CueName.REPEATED_STRIKES) == [(1.6, True), (4.2, False)]
    assert starts(run(seq(swings(pose, 60, [5, 45]))), CueName.REPEATED_STRIKES) == 0


def test_held_poses_give_no_strikes(pose, run):
    frames = seq([pose(), pose(wrist_dx=0.3, held=1), pose(held=2), pose(wrist_dx=0.3, held=3)])
    assert of(run(frames, median=1), CueName.STRIKE_MOTION) == []


def test_looking_around_needs_reversals(pose, run):
    turning = [pose(yaw=y) for y in [0, 0.5, 0.5, -0.5, -0.5, 0.5, 0.5] for _ in range(3)]
    assert starts(run(seq(turning)), CueName.LOOKING_AROUND) == 1
    once = [pose(yaw=y) for y in [0, 0.5, -0.5] for _ in range(5)]
    assert starts(run(seq(once)), CueName.LOOKING_AROUND) == 0


def test_sneaking_gait_needs_movement(pose, run):
    moving = seq([pose(50.0 + 5.0 * i, crouch="knees") for i in range(20)])
    assert starts(run(moving), CueName.SNEAKING_GAIT) == 1
    still = run(seq([pose(crouch="knees")] * 20))
    assert starts(still, CueName.CROUCHING) == 1
    assert starts(still, CueName.SNEAKING_GAIT) == 0
    upright = run(seq([pose(50.0 + 5.0 * i) for i in range(20)]))
    assert starts(upright, CueName.SNEAKING_GAIT) == 0


def test_hands_at_lock_duration(pose, run):
    at_lock = pose(300.0, wrist_at=(380.0, 300.0))
    assert of(run(seq([at_lock] * 20)), CueName.HANDS_AT_LOCK) == [(1.5, True)]
    brief = seq([at_lock] * 10 + [pose(300.0)] * 10)
    assert of(run(brief), CueName.HANDS_AT_LOCK) == []
    assert of(run(seq([at_lock] * 20), lock=None), CueName.HANDS_AT_LOCK) == []


def test_left_through_entry_when_the_end_becomes_known(pose, run):
    frames = seq([pose(300.0)] * 100 + [None] * 20)
    events = run(frames)
    # Last seen at 9.9 s; absent for more than 1.0 s first at 11.0 s.
    assert of(events, CueName.LEFT_THROUGH_ENTRY) == [(11.0, True), (11.5, False)]
    assert of(events, CueName.IN_ENTRY_ZONE) == [(0.0, True), (10.5, False)]
    assert of(events, CueName.DWELL) == [(8.0, True), (10.5, False)]
    assert of(run(frames[:110]), CueName.LEFT_THROUGH_ENTRY) == []
    outside = run(seq([pose(300.0)] * 5 + [pose(100.0)] * 5 + [None] * 20))
    assert of(outside, CueName.LEFT_THROUGH_ENTRY) == []


def test_track_end_closes_open_cues(pose, run):
    events = run(seq([pose(300.0, arm_up=True)] * 10 + [None] * 5), end_after=0.2)
    assert active_cues_at(events, 1.3) == [(CueName.LEFT_THROUGH_ENTRY, 0)]
    assert of(events, CueName.ARM_RAISED)[-1] == (1.2, False)


def test_motion_no_person(pose, run):
    events = run(seq([None] * 10, motion=0.1) + seq([None] * 10, start=10))
    assert of(events, CueName.MOTION_NO_PERSON) == [(0.5, True), (1.5, False)]
    assert events[0].track_id is None
    assert run(seq([pose()] * 10, motion=0.1)) == []
    assert run(seq([None] * 10, motion=0.01)) == []
    confirmed_late = run(seq([None] * 3 + [pose()] * 20, motion=0.1))
    assert of(confirmed_late, CueName.MOTION_NO_PERSON) == []


# --- whole engine -----------------------------------------------------------


def long_sequence(pose) -> list[FramePerception]:
    items = [None] * 10
    items += [pose(100.0 + 10 * i) for i in range(20)]
    items += [pose(300.0, yaw=y) for y in [0, 0.5, -0.5, 0.5, -0.5] for _ in range(4)]
    items += swings(pose, 40, [5, 15, 25], cx=300.0)
    items += [pose(250.0 + 3 * i, crouch="knees") for i in range(25)]
    items += [pose(300.0, arm_up=True, wrist_at=None)] * 10
    items += [pose(300.0, wrist_at=(380.0, 300.0))] * 25
    items += [pose(300.0)] * 30
    items += [None] * 30
    return seq(items, motion=0.1)


DISABLED_WHEN_MOVING = {
    CueName.IN_ENTRY_ZONE,
    CueName.DWELL,
    CueName.HANDS_AT_LOCK,
    CueName.LEFT_THROUGH_ENTRY,
    CueName.MOTION_NO_PERSON,
    CueName.SNEAKING_GAIT,
}


def test_moving_camera_never_emits_the_static_cues(pose, run):
    frames = long_sequence(pose)
    static = {e.cue for e in run(frames)}
    moving = {e.cue for e in run(frames, camera="moving")}
    assert static == set(CueName)
    assert moving == static - DISABLED_WHEN_MOVING


def random_frames(frames, rng) -> list[FramePerception]:
    out = []
    for frame in frames:
        kpts = [(rng.uniform(0, 500), rng.uniform(0, 500), rng.random()) for _ in range(17)]
        person = Person(track_id=rng.randrange(3), box_xyxy=(0, 0, 500, 500), det_conf=1, kpts=kpts)
        people = [person] if rng.random() < 0.8 else []
        out.append(frame.model_copy(update={"persons": people, "motion_score": rng.random()}))
    return out


def test_causality(pose, cfg):
    frames = long_sequence(pose)
    rng = random.Random(0)

    def run_engine(sequence):
        engine = CueEngine(
            cfg.cues,
            min_keypoint_conf=0.3,
            camera="static",
            entry=ENTRY,
            lock=LOCK,
            track_end_after_s=1.0,
        )
        events = []
        for frame in sequence:
            new = engine.step(frame)
            assert all(e.t == frame.t for e in new)
            events += new
        return events

    full = run_engine(frames)
    open_cues = set()
    for event in full:  # no double start, except the second dwell threshold
        key = (event.cue, event.track_id)
        if event.active:
            assert key not in open_cues or event.cue == CueName.DWELL
            open_cues.add(key)
        else:
            open_cues.remove(key)

    for cut in (5, 33, 61, 95, 130, 171, 205):
        head = [e for e in full if e.t <= frames[cut].t]
        assert run_engine(frames[: cut + 1]) == head
        altered = run_engine(frames[: cut + 1] + random_frames(frames[cut + 1 :], rng))
        assert [e for e in altered if e.t <= frames[cut].t] == head


def test_active_cues_at_unsorted_and_ignores_the_future():
    def event(t, cue, active, track=0):
        return CueEvent(t=t, track_id=track, cue=cue, active=active)

    events = [
        event(3.0, CueName.DWELL, False),
        event(1.0, CueName.DWELL, True),
        event(5.0, CueName.CROUCHING, True),
        event(2.0, CueName.DWELL, True),
        event(0.5, CueName.MOTION_NO_PERSON, True, None),
        event(1.0, CueName.STRIKE_MOTION, False),
        event(1.0, CueName.STRIKE_MOTION, True),
    ]
    motion = (CueName.MOTION_NO_PERSON, None)
    assert active_cues_at(events, 2.5) == [motion, (CueName.DWELL, 0)]
    assert active_cues_at(events, 4.0) == [motion]
    assert active_cues_at(events, 0.0) == []
