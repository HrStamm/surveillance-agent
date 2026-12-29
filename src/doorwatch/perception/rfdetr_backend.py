"""RF-DETR Keypoint behind the `PoseBackend` protocol: person boxes and 17 keypoints in one pass."""

import logging
import warnings
from collections.abc import Sequence
from importlib import metadata
from typing import Any

import numpy as np

from doorwatch.config import PerceptionConfig
from doorwatch.doctor import pick_device
from doorwatch.perception.base import PoseResult

_PERSON = "person"


class RfdetrKeypointBackend:
    name = "rfdetr_keypoint"

    def __init__(self, cfg: PerceptionConfig, device: str | None = None) -> None:
        from rfdetr import RFDETRKeypointPreview

        # The library reports checkpoint checks and optimisation hints as warnings on each load.
        logging.getLogger("rf-detr").setLevel(logging.ERROR)
        self.threshold = cfg.det_threshold
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._model: Any = RFDETRKeypointPreview(device=device or pick_device(cfg.device))
        self.device = str(self._model.model.device).split(":")[0]
        self.model_id = f"RF-DETR Keypoint preview (rfdetr {metadata.version('rfdetr')})"

    def predict(self, frames: Sequence[np.ndarray]) -> list[PoseResult]:
        """RGB uint8 frames in, one result per frame out."""
        if not frames:
            return []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = self._model.predict(
                list(frames), threshold=self.threshold, include_source_image=False
            )
        return [_to_result(key_points) for key_points in out]


def _to_result(key_points: Any) -> PoseResult:
    """`supervision.KeyPoints` of one frame, people only."""
    if len(key_points.xy) == 0:
        return PoseResult.empty()
    person = np.asarray(key_points.data["class_name"]) == _PERSON
    return PoseResult.create(
        key_points.data["xyxy"][person],
        key_points.detection_confidence[person],
        key_points.xy[person],
        key_points.keypoint_confidence[person],
    )


def create(cfg: PerceptionConfig, device: str | None = None) -> RfdetrKeypointBackend:
    return RfdetrKeypointBackend(cfg, device)
