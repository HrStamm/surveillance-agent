import pytest

from doorwatch.reasoning.base import ReasonerRequest
from doorwatch.reasoning.rules_backend import RulesReasoner
from doorwatch.schemas import Activity, CueName

C = CueName


def _request(*cues: CueName) -> ReasonerRequest:
    return ReasonerRequest("", [], [(cue, i) for i, cue in enumerate(cues)], 1)


@pytest.mark.parametrize(
    ("cues", "activity", "confidence"),
    [
        ([C.REPEATED_STRIKES, C.HANDS_AT_LOCK], Activity.FORCING_DOOR, 0.5),
        ([C.HANDS_AT_LOCK, C.CROUCHING, C.SNEAKING_GAIT], Activity.PICKING_LOCK, 0.5),
        ([C.HANDS_AT_LOCK, C.LOOKING_AROUND], Activity.PICKING_LOCK, 0.5),
        ([C.HANDS_AT_LOCK, C.DWELL], Activity.UNLOCKING_DOOR, 0.5),
        ([C.SNEAKING_GAIT, C.LOOKING_AROUND, C.DWELL], Activity.SNEAKING, 0.6),
        ([C.LOOKING_AROUND, C.IN_ENTRY_ZONE], Activity.LOITERING, 0.6),
        ([C.LOOKING_AROUND, C.DWELL], Activity.LOITERING, 0.6),
        ([C.DWELL, C.IN_ENTRY_ZONE], Activity.WAITING, 0.5),
        ([C.IN_ENTRY_ZONE], Activity.APPROACHING, 0.5),
        ([C.LOOKING_AROUND], Activity.UNCLEAR, 0.0),
        ([C.CROUCHING, C.STRIKE_MOTION], Activity.UNCLEAR, 0.0),
        ([], Activity.UNCLEAR, 0.0),
    ],
)
def test_mapping(cues, activity, confidence):
    reply = RulesReasoner().decide(_request(*cues))
    assert (reply.output.activity, reply.output.confidence) == (activity, confidence)
    assert reply.attempts == 0 and reply.valid


def test_evidence_and_determinism():
    reasoner = RulesReasoner()
    reasoner.warm_up()
    first = reasoner.decide(_request(C.HANDS_AT_LOCK, C.CROUCHING))
    second = reasoner.decide(_request(C.CROUCHING, C.HANDS_AT_LOCK))
    assert first == second
    assert "hands_at_lock" in first.output.evidence and "crouching" in first.output.evidence
