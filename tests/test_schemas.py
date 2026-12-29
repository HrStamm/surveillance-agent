import pytest
from pydantic import ValidationError

from doorwatch.schemas import (
    COCO17,
    COCO17_EDGES,
    Activity,
    CueEvent,
    CueName,
    FramePerception,
    FrameState,
    Person,
    ReasonerOutput,
    RiskLevel,
    Stage,
    State,
    VisibleCue,
    WindowDecision,
)

ENUMS = {
    Activity: (
        "no_person unclear walking_past approaching unlocking_door entering leaving "
        "ringing_or_knocking delivering_package waiting household_activity loitering "
        "peering_in testing_handle sneaking forcing_door forcing_window picking_lock "
        "climbing_through_window taking_items searching_rooms",
        21,
    ),
    RiskLevel: ("empty normal suspicious break_in", 4),
    State: ("IDLE NORMAL SUSPICIOUS ALERT", 4),
    VisibleCue: (
        "face_covered gloves tool_in_hand flashlight bag_or_backpack package "
        "keys_or_phone uniform_or_hi_vis dark_scene",
        9,
    ),
    CueName: (
        "in_entry_zone dwell crouching arm_raised strike_motion repeated_strikes "
        "looking_around sneaking_gait hands_at_lock left_through_entry motion_no_person",
        11,
    ),
    Stage: ("ingest perception cues reasoner fusion render", 6),
}

KPTS = [(1.0, 2.0, 0.5)] * 17
PERSON = Person(track_id=0, box_xyxy=(0, 0, 1, 1), det_conf=0.5, kpts=KPTS)
OUTPUT = ReasonerOutput(activity=Activity.WAITING, confidence=0.5)
MINIMAL = [
    PERSON,
    FramePerception(frame_idx=0, t=0.0, persons=[PERSON], motion_score=0.0),
    CueEvent(t=0.0, track_id=None, cue=CueName.DWELL, active=True),
    OUTPUT,
    WindowDecision(
        window_idx=0,
        t_start=0.0,
        t_end=1.0,
        frame_idxs=[0],
        output=OUTPUT,
        risk=RiskLevel.NORMAL,
        latency_s=1.0,
        visible_from_t=2.0,
        backend="rules",
        model="none",
        prompt_sha="x",
        raw="",
    ),
    FrameState(
        frame_idx=0,
        t=0.0,
        state=State.IDLE,
        activity=None,
        confidence=None,
        risk_score=0.0,
        active_cues=[],
        visible_cues=[],
        alert_since_t=None,
        analysing=False,
    ),
]


@pytest.mark.parametrize("enum", ENUMS)
def test_enum_values(enum):
    values, count = ENUMS[enum]
    assert [member.value for member in enum] == values.split()
    assert len(enum) == count


def test_joint_names():
    expected = ["nose"] + [
        f"{side}_{part}"
        for part in "eye ear shoulder elbow wrist hip knee ankle".split()
        for side in ("left", "right")
    ]
    assert COCO17 == expected
    assert len(COCO17) == 17


@pytest.mark.parametrize("model", MINIMAL, ids=lambda m: type(m).__name__)
def test_json_round_trip(model):
    assert type(model).model_validate_json(model.model_dump_json()) == model
    with pytest.raises(ValidationError):
        type(model).model_validate({**model.model_dump(), "extra_field": 1})


@pytest.mark.parametrize("change", [{"kpts": KPTS[:16]}, {"kpts_raw": KPTS[:16]}, {"track_id": -1}])
def test_person_rejects(change):
    with pytest.raises(ValidationError):
        Person.model_validate({**PERSON.model_dump(), **change})


@pytest.mark.parametrize(
    "change",
    [{"confidence": 1.2}, {"activity": "dancing"}, {"mood": "calm"}, {"evidence": "x" * 161}],
)
def test_reasoner_output_rejects(change):
    with pytest.raises(ValidationError):
        ReasonerOutput.model_validate({**OUTPUT.model_dump(), **change})


def test_frame_perception_without_provisional_loads():
    line = '{"frame_idx": 0, "t": 0.0, "persons": [], "motion_score": 0.0}'
    assert FramePerception.model_validate_json(line).provisional == []


def test_reasoner_json_schema():
    schema = ReasonerOutput.model_json_schema()
    assert schema["additionalProperties"] is False
    assert schema["$defs"]["Activity"]["enum"] == [a.value for a in Activity]


def test_edges_in_range():
    assert len(COCO17_EDGES) == 16
    assert all(0 <= i < len(COCO17) for edge in COCO17_EDGES for i in edge)
