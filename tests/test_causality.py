"""Spec 8.4: nothing at time T depends on anything after T."""

import numpy as np

from doorwatch.perception.base import PoseResult
from doorwatch.perception.tracking import PoseTracker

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


def _run(cfg, frames: list[PoseResult]) -> list[list[str]]:
    tracker = PoseTracker(cfg.perception, fps=30.0)
    return [[p.model_dump_json() for p in tracker.update(f, i)] for i, f in enumerate(frames)]


def test_perception_does_not_depend_on_later_frames(cfg):
    frames = _sequence(np.random.default_rng(0))
    full = _run(cfg, frames)
    assert any(full), "the sequence must report people for this test to mean anything"
    for cut in (0, 5, 9, 30, 60, 88):
        rng = np.random.default_rng(100 + cut)
        altered = frames[: cut + 1] + [_random_frame(rng) for _ in frames[cut + 1 :]]
        assert _run(cfg, altered)[: cut + 1] == full[: cut + 1], f"cut after frame {cut}"
