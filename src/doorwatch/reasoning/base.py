"""What every reasoner backend shares: request, reply, protocol, risk lookup and factory."""

from dataclasses import dataclass
from typing import Protocol

from doorwatch.config import ReasonerConfig
from doorwatch.i18n import activity_risk
from doorwatch.schemas import Activity, CueName, ReasonerOutput, RiskLevel


@dataclass(frozen=True)
class ReasonerRequest:
    prompt: str
    images: list[bytes]  # JPEG, in time order: one contact sheet, or one image per frame
    active_cues: list[tuple[CueName, int | None]]  # active at the end of the window
    n_persons: int  # confirmed persons in the newest frame


@dataclass(frozen=True)
class ReasonerReply:
    output: ReasonerOutput
    raw: str
    attempts: int
    valid: bool
    prompt_tokens: int | None = None
    output_tokens: int | None = None


class ReasonerError(RuntimeError):
    """The backend cannot be used, or a call did not reach the model."""


class Reasoner(Protocol):
    backend: str
    model: str
    is_local: bool

    def warm_up(self) -> None:
        """One uncounted call that loads the model. Raises `ReasonerError` if unusable."""
        ...

    def decide(self, request: ReasonerRequest) -> ReasonerReply:
        """Never raises for a bad model answer: it is returned as `unclear`, `valid=False`."""
        ...


def risk_for(activity: Activity, previous: RiskLevel | None) -> RiskLevel:
    """The risk of `activity`. `unclear` keeps the previous risk."""
    return activity_risk(activity) or previous or RiskLevel.NORMAL


def no_person_output() -> ReasonerOutput:
    return ReasonerOutput(activity=Activity.NO_PERSON, confidence=1.0)


def unclear_output() -> ReasonerOutput:
    return ReasonerOutput(activity=Activity.UNCLEAR, confidence=0.0)


def make_reasoner(cfg: ReasonerConfig) -> Reasoner:
    if cfg.backend == "ollama":
        from doorwatch.reasoning.ollama_backend import OllamaReasoner

        return OllamaReasoner(cfg)
    if cfg.backend == "anthropic":
        from doorwatch.reasoning.anthropic_backend import AnthropicReasoner

        return AnthropicReasoner(cfg)
    from doorwatch.reasoning.rules_backend import RulesReasoner

    return RulesReasoner()
