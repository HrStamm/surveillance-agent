"""ByteTrack with keypoints attached, display ids, age gate and held poses (spec 8.1)."""

from dataclasses import dataclass

import numpy as np
import supervision as sv
from trackers import ByteTrackTracker

from doorwatch.config import PerceptionConfig
from doorwatch.perception.base import PoseResult
from doorwatch.perception.smoothing import PoseSmoother
from doorwatch.schemas import Person

# trackers counts `lost_track_buffer` in frames at this rate and rescales it by `frame_rate`.
_BUFFER_REFERENCE_FPS = 30.0


@dataclass
class _Track:
    first_idx: int  # first frame the tracker returned it as confirmed
    last_idx: int  # last frame with a real detection
    display_id: int | None = None  # set when the track first passes the age gate
    person: Person | None = None  # last reported Person


class PoseTracker:
    """Turns per-frame detections into tracked people. Call once per frame, in order."""

    def __init__(self, cfg: PerceptionConfig, fps: float) -> None:
        self.cfg = cfg
        self.fps = fps
        self._tracker = ByteTrackTracker(
            lost_track_buffer=round(cfg.tracker.lost_track_buffer_s * _BUFFER_REFERENCE_FPS),
            frame_rate=fps,
            track_activation_threshold=cfg.tracker.track_activation_threshold,
            minimum_consecutive_frames=cfg.tracker.minimum_consecutive_frames,
            high_conf_det_threshold=cfg.tracker.high_conf_det_threshold,
        )
        self._smoother = PoseSmoother(cfg.one_euro, cfg.min_keypoint_conf, cfg.hold_lost_frames)
        self._tracks: dict[int, _Track] = {}  # by tracker id
        self._next_display_id = 1

    def update(self, result: PoseResult, frame_idx: int) -> list[Person]:
        tracked = self._tracker.update(
            sv.Detections(
                xyxy=result.xyxy.copy(),
                confidence=result.det_conf.copy(),
                data={"src_idx": np.arange(len(result))},
            )
        )
        # The tracker reorders rows: `src_idx` says which input row each one is.
        rows = sorted(
            (int(tracker_id), int(src))
            for tracker_id, src in zip(tracked.tracker_id, tracked.data["src_idx"], strict=True)
            if tracker_id != -1
        )
        people = [self._seen(tracker_id, result, src, frame_idx) for tracker_id, src in rows]
        people += self._held(frame_idx)
        return sorted((p for p in people if p is not None), key=lambda p: p.track_id)

    def _seen(self, tracker_id: int, result: PoseResult, src: int, frame_idx: int) -> Person | None:
        track = self._tracks.get(tracker_id)
        if track is None:
            track = self._tracks[tracker_id] = _Track(first_idx=frame_idx, last_idx=frame_idx - 1)
        dt = (frame_idx - track.last_idx) / self.fps
        track.last_idx = frame_idx

        xy, conf = result.kpts_xy[src], result.kpts_conf[src]
        smooth_xy, smooth_box = self._smoother.update(tracker_id, xy, conf, result.xyxy[src], dt)

        if track.display_id is None:
            if (frame_idx - track.first_idx) / self.fps < self.cfg.min_track_age_s:
                return None
            track.display_id = self._next_display_id
            self._next_display_id += 1

        track.person = Person(
            track_id=track.display_id,
            box_xyxy=tuple(smooth_box.tolist()),
            det_conf=float(result.det_conf[src]),
            kpts=_triples(smooth_xy, conf),
            kpts_raw=_triples(xy, conf),
        )
        return track.person

    def _held(self, frame_idx: int) -> list[Person]:
        """Repeat the last pose of reported tracks that have no detection in this frame."""
        held: list[Person] = []
        for tracker_id, track in self._tracks.items():
            missed = frame_idx - track.last_idx
            if missed == 0:
                continue
            if track.person is not None and missed <= self.cfg.hold_lost_frames:
                held.append(track.person.model_copy(update={"held": missed}, deep=True))
            if missed > self._tracker.maximum_frames_without_update:
                self._smoother.drop(tracker_id)  # ByteTrack has forgotten this id
        return held


def _triples(xy: np.ndarray, conf: np.ndarray) -> list[tuple[float, float, float]]:
    return [(float(x), float(y), float(c)) for (x, y), c in zip(xy, conf, strict=True)]


def skeleton_ok(person: Person, min_keypoint_conf: float, min_joints: int) -> bool:
    """True when at least `min_joints` joints are at or above the confidence."""
    return sum(conf >= min_keypoint_conf for _, _, conf in person.kpts) >= min_joints
