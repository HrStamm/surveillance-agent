"""Shared fixtures: synthetic frames, keypoints and decisions. No footage, no models."""

from collections.abc import Callable, Sequence

import numpy as np
import pytest

from doorwatch.config import Config, load_config
from doorwatch.schemas import (
    Activity,
    FramePerception,
    Person,
    ReasonerOutput,
    RiskLevel,
    VisibleCue,
    WindowDecision,
)

Keypoints = list[tuple[float, float, float]]

# (dx, height above the feet), both as fractions of body height, COCO17 order.
_STANDING: list[tuple[float, float]] = [
    (0.00, 0.93), (0.02, 0.95), (-0.02, 0.95), (0.04, 0.94), (-0.04, 0.94),
    (0.12, 0.81), (-0.12, 0.81), (0.15, 0.63), (-0.15, 0.63),
    (0.16, 0.47), (-0.16, 0.47), (0.08, 0.50), (-0.08, 0.50),
    (0.08, 0.27), (-0.08, 0.27), (0.08, 0.02), (-0.08, 0.02),
]  # fmt: skip


@pytest.fixture(autouse=True)
def _isolated_outputs(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch):
    """No test can write into the real outputs/ directory."""
    monkeypatch.setenv("DOORWATCH_OUTPUTS", str(tmp_path_factory.mktemp("outputs")))


@pytest.fixture
def cfg() -> Config:
    return load_config()


@pytest.fixture
def make_frames() -> Callable[..., list[np.ndarray]]:
    def _make(n: int, width: int = 320, height: int = 180, moving: bool = True) -> list[np.ndarray]:
        rect_w, rect_h = width // 8, height // 3
        patch = max(4, height // 12)
        frames = []
        for i in range(n):
            frame = np.full((height, width, 3), 20, dtype=np.uint8)
            progress = i / max(n - 1, 1) if moving else 0.5
            x = int(progress * (width - rect_w))
            y = (height - rect_h) // 2
            frame[y : y + rect_h, x : x + rect_w] = (220, 220, 220)
            frame[:patch, :patch] = (255, 0, 0)  # RGB red
            frames.append(frame)
        return frames

    return _make


@pytest.fixture
def standing_kpts() -> Callable[..., Keypoints]:
    def _make(cx: float, foot_y: float, height: float, conf: float = 0.9) -> Keypoints:
        return [(cx + dx * height, foot_y - up * height, conf) for dx, up in _STANDING]

    return _make


@pytest.fixture
def make_person() -> Callable[..., Person]:
    def _make(track_id: int, kpts: Keypoints, det_conf: float = 0.9) -> Person:
        xs = [x for x, _, _ in kpts]
        ys = [y for _, y, _ in kpts]
        margin = 0.05 * (max(ys) - min(ys))
        box = (min(xs) - margin, min(ys) - margin, max(xs) + margin, max(ys) + margin)
        return Person(track_id=track_id, box_xyxy=box, det_conf=det_conf, kpts=kpts)

    return _make


@pytest.fixture
def walk_sequence(standing_kpts, make_person) -> Callable[..., list[FramePerception]]:
    def _make(
        n_frames: int,
        fps: float = 30.0,
        x0: float = 40.0,
        x1: float = 280.0,
        foot_y: float = 170.0,
        height: float = 120.0,
    ) -> list[FramePerception]:
        frames = []
        for i in range(n_frames):
            cx = x0 + (x1 - x0) * i / max(n_frames - 1, 1)
            person = make_person(0, standing_kpts(cx, foot_y, height))
            frames.append(
                FramePerception(frame_idx=i, t=i / fps, persons=[person], motion_score=0.05)
            )
        return frames

    return _make


@pytest.fixture
def make_decision() -> Callable[..., WindowDecision]:
    def _make(
        window_idx: int,
        t_end: float,
        activity: Activity,
        confidence: float = 0.9,
        latency_s: float = 1.0,
        visible_cues: Sequence[VisibleCue] = (),
        *,
        risk: RiskLevel,
        fps: float = 30.0,
        backend: str = "rules",
        model: str = "test",
    ) -> WindowDecision:
        t_start = max(0.0, t_end - 2.0)
        frame_idxs = [round((t_start + (t_end - t_start) * k / 4) * fps) for k in range(1, 5)]
        return WindowDecision(
            window_idx=window_idx,
            t_start=t_start,
            t_end=t_end,
            frame_idxs=frame_idxs,
            output=ReasonerOutput(
                activity=activity, confidence=confidence, visible_cues=list(visible_cues)
            ),
            risk=risk,
            latency_s=latency_s,
            visible_from_t=t_end + latency_s,
            backend=backend,
            model=model,
            prompt_sha="test",
            raw="",
        )

    return _make
