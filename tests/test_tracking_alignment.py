"""Keypoints stay with their track, plus display ids, age gate and held poses."""

import numpy as np
import pytest

from doorwatch.perception.base import (
    PoseResult,
    make_backend,
    motion_score,
    to_motion_gray,
)
from doorwatch.perception.tracking import PoseTracker, skeleton_ok

FPS = 30.0
# One recognisable keypoint pattern per person, as fractions of its box.
_PATTERNS = np.random.default_rng(1).uniform(0.1, 0.9, (3, 17, 2))


def _det(who: int, i: int, conf: float = 0.9) -> tuple[np.ndarray, np.ndarray, float]:
    """Box, keypoints and confidence of person `who` at frame `i`."""
    x = [50.0 + 4.0 * i, 600.0 - 4.0 * i, 900.0 + 2.0 * i][who]
    y = [50.0, 400.0, 50.0][who]
    box = np.array([x, y, x + 80.0, y + 200.0], dtype=np.float32)
    kpts = (box[:2] + _PATTERNS[who] * (box[2:] - box[:2])).astype(np.float32)
    return box, kpts, conf


def _result(dets: list[tuple[np.ndarray, np.ndarray, float]]) -> PoseResult:
    if not dets:
        return PoseResult.empty()
    boxes, kpts, conf = zip(*dets, strict=True)
    return PoseResult.create(
        np.stack(boxes), np.array(conf), np.stack(kpts), np.full((len(dets), 17), 0.9)
    )


def _who(person) -> int:
    """Which synthetic person a reported box belongs to (the rows are 350 px apart)."""
    x1, y1 = person.box_xyxy[:2]
    if y1 > 225.0:
        return 1
    return 2 if x1 > 800.0 else 0


def test_keypoints_follow_their_box_when_rows_are_shuffled(cfg):
    tracker = PoseTracker(cfg.perception, FPS)
    rng = np.random.default_rng(0)
    ids: dict[int, set[int]] = {0: set(), 1: set()}
    for i in range(60):
        dets = [_det(0, i), _det(1, i)]
        order = rng.permutation(2)
        for person in tracker.update(_result([dets[k] for k in order]), i):
            who = _who(person)
            ids[who].add(person.track_id)
            box, kpts, _ = dets[who]
            assert np.allclose(np.array(person.kpts_raw)[:, :2], kpts)
            # The smoothed pose keeps the pattern of the same person.
            x1, y1, x2, y2 = person.box_xyxy
            relative = (np.array(person.kpts)[:, :2] - (x1, y1)) / (x2 - x1, y2 - y1)
            assert np.allclose(relative, _PATTERNS[who], atol=0.1)
    assert sorted(ids[0] | ids[1]) == [1, 2]
    assert len(ids[0]) == len(ids[1]) == 1


def test_display_ids_follow_first_reported_appearance(cfg):
    tracker = PoseTracker(cfg.perception, FPS)
    seen: list[list[tuple[int, int]]] = []
    for i in range(60):
        dets = [_det(1, i)] + ([_det(0, i)] if i >= 20 else [])
        seen.append([(p.track_id, _who(p)) for p in tracker.update(_result(dets), i)])
    assert seen[20] == [(1, 1)]
    assert seen[-1] == [(1, 1), (2, 0)]
    assert {pair for frame in seen for pair in frame} == {(1, 1), (2, 0)}


def test_short_track_is_not_reported_and_takes_no_id(cfg):
    tracker = PoseTracker(cfg.perception, FPS)
    reported = []
    for i in range(60):
        dets = [_det(0, i)] if i < 6 else []
        if i >= 20:
            dets = [_det(1, i)]
        reported += [(i, p.track_id, _who(p)) for p in tracker.update(_result(dets), i)]
    assert {(tid, who) for _, tid, who in reported} == {(1, 1)}
    # Confirmed at frame 21, and 0.25 s at 30 fps is 8 frames later.
    assert reported[0][0] == 29


def test_missing_person_is_held_then_returns_with_the_same_id(cfg):
    tracker = PoseTracker(cfg.perception, FPS)
    hold = cfg.perception.hold_lost_frames
    gaps = {20, 21, *range(30, 30 + hold + 3)}
    out = [tracker.update(_result([] if i in gaps else [_det(0, i)]), i) for i in range(50)]

    before = out[19][0]
    for frame, held in ((20, 1), (21, 2)):
        (person,) = out[frame]
        assert person.held == held
        assert person.model_copy(update={"held": 0}) == before
    assert (out[22][0].held, out[22][0].track_id) == (0, before.track_id)

    assert [out[30 + n][0].held for n in range(hold)] == list(range(1, hold + 1))
    assert all(out[i] == [] for i in range(30 + hold, 30 + hold + 3))
    back = out[30 + hold + 3][0]
    assert (back.held, back.track_id) == (0, before.track_id)


@pytest.mark.parametrize("fps", [15.0, 60.0])
def test_lost_track_buffer_is_in_seconds_at_any_frame_rate(cfg, fps):
    def ids_after_gap(seconds: float) -> set[int]:
        tracker = PoseTracker(cfg.perception, fps)
        start = round(fps)
        end = start + round(seconds * fps)
        ids = set()
        for i in range(end + round(fps)):
            det = _det(0, 0)  # standing still
            for person in tracker.update(_result([] if start <= i < end else [det]), i):
                ids.add(person.track_id)
        return ids

    assert ids_after_gap(1.2) == {1}
    assert ids_after_gap(2.0) == {1, 2}


def test_frames_without_detections(cfg):
    tracker = PoseTracker(cfg.perception, FPS)
    assert tracker.update(PoseResult.empty(), 0) == []
    for i in range(1, 15):
        tracker.update(_result([_det(0, i)]), i)
    assert [p.held for p in tracker.update(PoseResult.empty(), 15)] == [1]


@pytest.mark.parametrize(("offset", "starts"), [(-0.05, False), (0.05, True)])
def test_only_detections_over_the_threshold_start_a_track(cfg, offset, starts):
    tracker = PoseTracker(cfg.perception, FPS)
    conf = cfg.perception.tracker.high_conf_det_threshold + offset
    out = [tracker.update(_result([_det(0, i, conf)]), i) for i in range(30)]
    assert any(out) == starts


def test_skeleton_ok(make_person, standing_kpts):
    person = make_person(1, standing_kpts(100, 200, 120, conf=0.5))
    assert skeleton_ok(person, 0.5, 17)
    assert not skeleton_ok(person, 0.6, 1)


def test_pose_result_rejects_wrong_shapes():
    assert len(PoseResult.empty()) == 0
    with pytest.raises(ValueError, match="kpts_xy"):
        PoseResult.create(np.zeros((1, 4)), np.zeros(1), np.zeros((1, 5, 2)), np.zeros((1, 17)))


@pytest.mark.parametrize("backend", ["rfdetr_keypoint", "ultralytics_pose"])
def test_missing_backend_module_is_named(cfg, monkeypatch, backend):
    def missing(name):
        raise ModuleNotFoundError(f"No module named {name!r}")

    monkeypatch.setattr("importlib.import_module", missing)
    with pytest.raises(ImportError, match=backend) as error:
        make_backend(cfg.perception.model_copy(update={"backend": backend}))
    assert ("`yolo` extra" in str(error.value)) == (backend == "ultralytics_pose")


def test_motion_score():
    black = to_motion_gray(np.zeros((90, 320, 3), np.uint8), 160)
    white = to_motion_gray(np.full((90, 320, 3), 255, np.uint8), 160)
    assert black.shape == (45, 160) and black.dtype == np.float32
    assert motion_score(None, white) == 0.0
    assert motion_score(black, white) == pytest.approx(1.0)
