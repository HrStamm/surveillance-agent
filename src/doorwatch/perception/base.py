"""The pose backend contract and the motion score (spec 8.1). No model code here."""

import importlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, Self

import numpy as np

from doorwatch.config import PerceptionConfig
from doorwatch.schemas import COCO17

_BACKEND_MODULES = {
    "rfdetr_keypoint": "doorwatch.perception.rfdetr_backend",
    "ultralytics_pose": "doorwatch.perception.ultralytics_backend",
}


@dataclass(frozen=True)
class PoseResult:
    """The people found in one frame. Row i of every array is the same person."""

    xyxy: np.ndarray  # (N, 4) float32 pixels
    det_conf: np.ndarray  # (N,)
    kpts_xy: np.ndarray  # (N, 17, 2)
    kpts_conf: np.ndarray  # (N, 17)

    @classmethod
    def create(
        cls, xyxy: np.ndarray, det_conf: np.ndarray, kpts_xy: np.ndarray, kpts_conf: np.ndarray
    ) -> Self:
        """Convert to float32 and check the shapes."""
        arrays = [np.asarray(a, dtype=np.float32) for a in (xyxy, det_conf, kpts_xy, kpts_conf)]
        n = len(arrays[1]) if arrays[1].ndim else 0
        joints = len(COCO17)
        expected = {
            "xyxy": (n, 4),
            "det_conf": (n,),
            "kpts_xy": (n, joints, 2),
            "kpts_conf": (n, joints),
        }
        for (name, shape), array in zip(expected.items(), arrays, strict=True):
            if array.shape != shape:
                raise ValueError(f"{name}: expected shape {shape}, got {array.shape}")
        return cls(*arrays)

    @classmethod
    def empty(cls) -> Self:
        joints = len(COCO17)
        return cls.create(
            np.empty((0, 4)), np.empty(0), np.empty((0, joints, 2)), np.empty((0, joints))
        )

    def __len__(self) -> int:
        return len(self.det_conf)


class PoseBackend(Protocol):
    name: str  # the config value, for example "rfdetr_keypoint"
    model_id: str  # human readable, goes into the video footer
    device: str

    def predict(self, frames: Sequence[np.ndarray]) -> list[PoseResult]:
        """RGB uint8 frames in, one result per frame out, in pixels of the given frames."""
        ...


def make_backend(cfg: PerceptionConfig, device: str | None = None) -> PoseBackend:
    """Import the configured backend module and call its `create(cfg, device)`."""
    try:
        module = importlib.import_module(_BACKEND_MODULES[cfg.backend])
        return module.create(cfg, device)
    except ImportError as exc:
        hint = (
            " It needs the `yolo` extra: uv sync --extra yolo"
            if cfg.backend == "ultralytics_pose"
            else ""
        )
        raise ImportError(f"pose backend {cfg.backend!r} is not available: {exc}.{hint}") from exc


def to_motion_gray(frame_rgb: np.ndarray, width: int) -> np.ndarray:
    """Greyscale float32 in 0..1, scaled down to `width` pixels wide (never up)."""
    import cv2

    height, full_width = frame_rgb.shape[:2]
    width = min(width, full_width)
    size = (width, max(1, round(height * width / full_width)))
    gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
    return cv2.resize(gray, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def motion_score(prev: np.ndarray | None, cur: np.ndarray) -> float:
    """Mean absolute difference in 0..1, or 0.0 for the first frame."""
    if prev is None:
        return 0.0
    return float(np.mean(np.abs(cur - prev)))
