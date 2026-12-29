"""Cues to decisions by fixed rules: no model. The weakest row of the ablation."""

from doorwatch.reasoning.base import ReasonerReply, ReasonerRequest, unclear_output
from doorwatch.schemas import Activity, CueName, ReasonerOutput

C = CueName

# (all of these, at least one of these (if any), activity, confidence). First match wins.
_RULES: list[tuple[set[CueName], set[CueName], Activity, float]] = [
    ({C.REPEATED_STRIKES}, set(), Activity.FORCING_DOOR, 0.5),
    ({C.HANDS_AT_LOCK}, {C.CROUCHING, C.LOOKING_AROUND}, Activity.PICKING_LOCK, 0.5),
    ({C.HANDS_AT_LOCK}, set(), Activity.UNLOCKING_DOOR, 0.5),
    ({C.SNEAKING_GAIT}, set(), Activity.SNEAKING, 0.6),
    ({C.LOOKING_AROUND}, {C.IN_ENTRY_ZONE, C.DWELL}, Activity.LOITERING, 0.6),
    ({C.DWELL}, set(), Activity.WAITING, 0.5),
    ({C.IN_ENTRY_ZONE}, set(), Activity.APPROACHING, 0.5),
]


def _decide(cues: set[CueName]) -> ReasonerOutput:
    for required, any_of, activity, confidence in _RULES:
        if required <= cues and (not any_of or any_of & cues):
            matched = sorted(required | (any_of & cues))
            return ReasonerOutput(
                activity=activity,
                confidence=confidence,
                evidence=f"rule on cues: {', '.join(matched)}",
            )
    return unclear_output()


class RulesReasoner:
    backend = "rules"
    model = "rules-v1"
    is_local = True

    def warm_up(self) -> None:
        """Nothing to load."""

    def decide(self, request: ReasonerRequest) -> ReasonerReply:
        output = _decide({cue for cue, _ in request.active_cues})
        return ReasonerReply(output=output, raw=output.model_dump_json(), attempts=0, valid=True)
