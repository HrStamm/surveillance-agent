"""YOLO pose through `ultralytics` (AGPL-3.0): the fallback behind the `PoseBackend` protocol.

Needs the optional extra: `uv sync --extra yolo`. Written against the documented ultralytics pose
API; it could not be run here because the package is not installed.
"""

from collections.abc import Sequence
from importlib import metadata
from typing import Any

import numpy as np

from doorwatch.config import PerceptionConfig
from doorwatch.doctor import pick_device
from doorwatch.perception.base import PoseResult

_WEIGHTS = "yolo26m-pose.pt"


class UltralyticsPoseBackend:
    name = "ultralytics_pose"

    def __init__(self, cfg: PerceptionConfig, device: str | None = None) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError("ultralytics is not installed: run `uv sync --extra yolo`") from exc

        self.threshold = cfg.det_threshold
        self.device = device or pick_device(cfg.device)
        self._model: Any = YOLO(_WEIGHTS)
        self.model_id = f"YOLO26m pose (ultralytics {metadata.version('ultralytics')})"

    def predict(self, frames: Sequence[np.ndarray]) -> list[PoseResult]:
        """RGB uint8 frames in, one result per frame out."""
        if not frames:
            return []
        # ultralytics reads numpy arrays as BGR.
        results = self._model.predict(
            [frame[..., ::-1].copy() for frame in frames],
            conf=self.threshold,
            classes=[0],  # person
            device=self.device,
            verbose=False,
        )
        return [_to_result(result) for result in results]


def _to_result(result: Any) -> PoseResult:
    if len(result.boxes) == 0:
        return PoseResult.empty()
    return PoseResult.create(
        result.boxes.xyxy.cpu().numpy(),
        result.boxes.conf.cpu().numpy(),
        result.keypoints.xy.cpu().numpy(),
        result.keypoints.conf.cpu().numpy(),
    )


def create(cfg: PerceptionConfig, device: str | None = None) -> UltralyticsPoseBackend:
    return UltralyticsPoseBackend(cfg, device)
