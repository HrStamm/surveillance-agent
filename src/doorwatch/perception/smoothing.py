"""Causal One Euro smoothing per track and joint (spec 8.1)."""

import math

import numpy as np

from doorwatch.config import OneEuroConfig
from doorwatch.schemas import COCO17


def _alpha(cutoff: float | np.ndarray, dt: float) -> float | np.ndarray:
    r = 2.0 * math.pi * cutoff * dt
    return r / (r + 1.0)


class OneEuroFilter:
    """The One Euro filter for a vector. Uses only the current and earlier samples."""

    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x: np.ndarray | None = None
        self._dx: np.ndarray | None = None

    def filter(self, x: np.ndarray, dt: float, speed_scale: float = 1.0) -> np.ndarray:
        x = np.array(x, dtype=np.float64)
        if self._x is None:
            self._x, self._dx = x, np.zeros_like(x)
            return x.copy()
        a_d = _alpha(self.d_cutoff, dt)
        self._dx = a_d * (x - self._x) / dt + (1.0 - a_d) * self._dx
        cutoff = self.min_cutoff + self.beta * np.abs(self._dx * speed_scale)
        a = _alpha(cutoff, dt)
        self._x = a * x + (1.0 - a) * self._x
        return self._x.copy()


class _TrackFilters:
    def __init__(self, cfg: OneEuroConfig) -> None:
        def new() -> OneEuroFilter:
            return OneEuroFilter(cfg.min_cutoff, cfg.beta, cfg.d_cutoff)

        self.new = new
        self.box = new()
        self.joints = [new() for _ in COCO17]
        self.low_count = [0] * len(COCO17)  # consecutive updates below the threshold
        self.pending_dt = [0.0] * len(COCO17)  # time since the joint filter last ran


class PoseSmoother:
    def __init__(
        self, one_euro_cfg: OneEuroConfig, min_keypoint_conf: float, max_gap_frames: int
    ) -> None:
        self.cfg = one_euro_cfg
        self.min_keypoint_conf = min_keypoint_conf
        self.max_gap_frames = max_gap_frames
        self._tracks: dict[int, _TrackFilters] = {}

    def update(
        self,
        track_id: int,
        kpts_xy: np.ndarray,
        kpts_conf: np.ndarray,
        box_xyxy: np.ndarray,
        dt: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return smoothed keypoints (17, 2) and box (4,). `dt` is seconds since the last call."""
        state = self._tracks.get(track_id)
        if state is None:
            state = self._tracks[track_id] = _TrackFilters(self.cfg)
        height = max(float(box_xyxy[3] - box_xyxy[1]), 1.0)
        speed_scale = self.cfg.ref_box_height_px / height

        smoothed = np.array(kpts_xy, dtype=np.float64)
        for j, conf in enumerate(kpts_conf):
            state.pending_dt[j] += dt
            if conf < self.min_keypoint_conf:
                state.low_count[j] += 1
                if state.low_count[j] > self.max_gap_frames:
                    state.joints[j] = state.new()
                continue
            smoothed[j] = state.joints[j].filter(smoothed[j], state.pending_dt[j], speed_scale)
            state.low_count[j] = 0
            state.pending_dt[j] = 0.0
        return smoothed, state.box.filter(box_xyxy, dt, speed_scale)

    def drop(self, track_id: int) -> None:
        self._tracks.pop(track_id, None)
