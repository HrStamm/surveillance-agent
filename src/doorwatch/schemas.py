"""Data contracts shared by every pipeline stage (spec 5.3).

Coordinates are pixels in the ingested video. Time is seconds from the start of the ingested
clip: ``t = frame_idx / fps``.
"""

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

COCO17: list[str] = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]  # fmt: skip

COCO17_EDGES: list[tuple[int, int]] = [
    (15, 13), (13, 11), (16, 14), (14, 12),  # legs
    (11, 12), (5, 11), (6, 12), (5, 6),  # torso
    (5, 7), (7, 9), (6, 8), (8, 10),  # arms
    (0, 1), (0, 2), (1, 3), (2, 4),  # head
]  # fmt: skip


class Stage(StrEnum):
    """Pipeline stages. The values are also the cache file stems."""

    INGEST = "ingest"
    PERCEPTION = "perception"
    CUES = "cues"
    REASONER = "reasoner"
    FUSION = "fusion"
    RENDER = "render"


class RiskLevel(StrEnum):
    EMPTY = "empty"
    NORMAL = "normal"
    SUSPICIOUS = "suspicious"
    BREAK_IN = "break_in"


class State(StrEnum):
    IDLE = "IDLE"
    NORMAL = "NORMAL"
    SUSPICIOUS = "SUSPICIOUS"
    ALERT = "ALERT"


class Activity(StrEnum):
    NO_PERSON = "no_person"
    UNCLEAR = "unclear"
    WALKING_PAST = "walking_past"
    APPROACHING = "approaching"
    UNLOCKING_DOOR = "unlocking_door"
    ENTERING = "entering"
    LEAVING = "leaving"
    RINGING_OR_KNOCKING = "ringing_or_knocking"
    DELIVERING_PACKAGE = "delivering_package"
    WAITING = "waiting"
    HOUSEHOLD_ACTIVITY = "household_activity"
    LOITERING = "loitering"
    PEERING_IN = "peering_in"
    TESTING_HANDLE = "testing_handle"
    SNEAKING = "sneaking"
    FORCING_DOOR = "forcing_door"
    FORCING_WINDOW = "forcing_window"
    PICKING_LOCK = "picking_lock"
    CLIMBING_THROUGH_WINDOW = "climbing_through_window"
    TAKING_ITEMS = "taking_items"
    SEARCHING_ROOMS = "searching_rooms"


class VisibleCue(StrEnum):  # reported by the reasoner
    FACE_COVERED = "face_covered"
    GLOVES = "gloves"
    TOOL_IN_HAND = "tool_in_hand"
    FLASHLIGHT = "flashlight"
    BAG_OR_BACKPACK = "bag_or_backpack"
    PACKAGE = "package"
    KEYS_OR_PHONE = "keys_or_phone"
    UNIFORM_OR_HI_VIS = "uniform_or_hi_vis"
    DARK_SCENE = "dark_scene"


class CueName(StrEnum):  # computed from keypoints and zones
    IN_ENTRY_ZONE = "in_entry_zone"
    DWELL = "dwell"
    CROUCHING = "crouching"
    ARM_RAISED = "arm_raised"
    STRIKE_MOTION = "strike_motion"
    REPEATED_STRIKES = "repeated_strikes"
    LOOKING_AROUND = "looking_around"
    SNEAKING_GAIT = "sneaking_gait"
    HANDS_AT_LOCK = "hands_at_lock"
    LEFT_THROUGH_ENTRY = "left_through_entry"
    MOTION_NO_PERSON = "motion_no_person"


class _Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Person(_Contract):
    track_id: int = Field(ge=0)  # stable within a clip
    box_xyxy: tuple[float, float, float, float]
    det_conf: float
    kpts: list[tuple[float, float, float]]  # 17 x (x, y, conf), COCO17 order, smoothed
    held: int = 0  # frames this pose has been held since the last real detection
    kpts_raw: list[tuple[float, float, float]] | None = None  # unsmoothed, same layout as kpts

    @field_validator("kpts", "kpts_raw")
    @classmethod
    def _seventeen_joints(
        cls, value: list[tuple[float, float, float]] | None
    ) -> list[tuple[float, float, float]] | None:
        if value is not None and len(value) != len(COCO17):
            raise ValueError(f"expected {len(COCO17)} keypoints, got {len(value)}")
        return value


class FramePerception(_Contract):
    frame_idx: int
    t: float
    persons: list[Person]
    motion_score: float  # mean abs frame difference, 0..1
    # detections of this frame that are not reported as a track yet; for drawing only
    provisional: list[Person] = Field(default_factory=list)


class CueEvent(_Contract):
    t: float
    track_id: int | None
    cue: CueName
    active: bool  # start (True) or end (False) of the cue
    value: float | None = None


class ReasonerOutput(_Contract):  # exactly what the model must return
    activity: Activity
    confidence: float = Field(ge=0.0, le=1.0)
    visible_cues: list[VisibleCue] = Field(default_factory=list)
    evidence: str = Field(default="", max_length=160)  # English, logged only


class WindowDecision(_Contract):
    window_idx: int
    t_start: float
    t_end: float
    frame_idxs: list[int]
    output: ReasonerOutput
    risk: RiskLevel  # looked up from the activity, never from the model
    latency_s: float  # measured wall clock for this call
    visible_from_t: float  # t_end + latency_s
    backend: str
    model: str
    prompt_sha: str
    raw: str
    triggered_by: Literal["track", "motion", "none"] = "track"
    attempts: int = 1  # model calls made: 0 when a rule emitted it, 2 after one retry
    valid: bool = True  # False when still invalid after the retry and `unclear` was recorded
    dropped_before: int = 0  # stride ticks skipped since the previous window (model busy)
    cue_hints: str = ""  # the hint line that was given to the model
    cropped: bool = False  # whether the frames were cropped around the people
    prompt_tokens: int | None = None  # of the last model call, when the backend reports it
    output_tokens: int | None = None


class FrameState(_Contract):
    frame_idx: int
    t: float
    state: State
    activity: Activity | None  # from the latest decision visible at t
    confidence: float | None
    risk_score: float  # 0..1, display value for the meter
    active_cues: list[CueName]
    visible_cues: list[VisibleCue]
    alert_since_t: float | None
    analysing: bool  # a person is in view but no decision is visible yet
    first_person_t: float | None = None  # first frame with a confirmed person, once known at t
    n_persons: int = 0
