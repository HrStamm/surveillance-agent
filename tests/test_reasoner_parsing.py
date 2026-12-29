import json
import sys
from types import SimpleNamespace

import pytest

from doorwatch.config import load_config
from doorwatch.reasoning.anthropic_backend import AnthropicReasoner
from doorwatch.reasoning.base import ReasonerError, ReasonerRequest, risk_for
from doorwatch.reasoning.ollama_backend import OllamaReasoner, parse_reply, resolve_model
from doorwatch.schemas import Activity, ReasonerOutput, RiskLevel, VisibleCue

VALID = {"activity": "waiting", "confidence": 0.7, "visible_cues": ["gloves"], "evidence": "x"}
REQUEST = ReasonerRequest("the prompt", [b"jpeg-1", b"jpeg-2"], [], 1)


def _cfg(**updates):
    return load_config().reasoner.model_copy(update=updates)


@pytest.mark.parametrize(
    "raw",
    [
        json.dumps(VALID),
        f"  ```json\n{json.dumps(VALID)}\n```  ",
        f"Here is my answer: {json.dumps(VALID)} Hope that {{helps}}.",
    ],
)
def test_parse_valid(raw):
    assert parse_reply(raw) == ReasonerOutput(**VALID)


def test_parse_cleans_evidence_and_duplicate_cues():
    out = parse_reply(
        json.dumps({**VALID, "evidence": "e" * 300, "visible_cues": ["gloves", "gloves"]})
    )
    assert len(out.evidence) == 160
    assert out.visible_cues == [VisibleCue.GLOVES]


@pytest.mark.parametrize(
    "raw",
    [
        "no json here",
        '{"activity": "waiting",',
        json.dumps({**VALID, "activity": "dancing"}),
        json.dumps({**VALID, "confidence": 1.5}),
        json.dumps({**VALID, "confidence": "0.5"}),
        json.dumps({"activity": "waiting"}),
        json.dumps({**VALID, "name": "x"}),
        json.dumps({**VALID, "visible_cues": ["hat"]}),
    ],
)
def test_parse_invalid(raw):
    with pytest.raises(ValueError):
        parse_reply(raw)


class FakeOllama:
    def __init__(self, *answers, installed=(), blind=()):
        self.answers = list(answers)
        self.calls: list[dict] = []
        self.installed, self.blind = installed, blind

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return SimpleNamespace(
            message=SimpleNamespace(content=answer),
            prompt_eval_count=100 + len(self.calls),
            eval_count=20,
        )

    def list(self):
        return SimpleNamespace(models=[SimpleNamespace(model=m) for m in self.installed])

    def show(self, name):
        capabilities = ["completion"] if name in self.blind else ["completion", "vision"]
        return SimpleNamespace(capabilities=capabilities)


def _ollama(*answers, **cfg):
    client = FakeOllama(*answers)
    return OllamaReasoner(_cfg(model="m:1", **cfg), client), client


def test_valid_at_first_try():
    reasoner, client = _ollama(json.dumps(VALID), temperature=0.2, think=True)
    reply = reasoner.decide(REQUEST)
    assert reply.valid and reply.attempts == 1
    assert (reply.prompt_tokens, reply.output_tokens) == (101, 20)
    call = client.calls[0]
    assert call["messages"][0]["images"] == [b"jpeg-1", b"jpeg-2"]
    assert "$ref" not in json.dumps(call["format"])
    assert call["think"] is True and call["options"] == {"temperature": 0.2}


def test_invalid_then_valid():
    reasoner, client = _ollama("nonsense", json.dumps(VALID))
    reply = reasoner.decide(REQUEST)
    assert reply.valid and reply.attempts == 2 and "nonsense" in reply.raw
    messages = client.calls[1]["messages"]
    assert messages[1] == {"role": "assistant", "content": "nonsense"}
    assert "no JSON object" in messages[2]["content"]
    assert reply.prompt_tokens == 102


def test_invalid_twice_is_unclear():
    reasoner, _ = _ollama("first bad", "second bad")
    reply = reasoner.decide(REQUEST)
    assert not reply.valid and reply.attempts == 2
    assert reply.output.activity is Activity.UNCLEAR and reply.output.confidence == 0.0
    assert "first bad" in reply.raw and "second bad" in reply.raw


def test_transport_error_surfaces():
    reasoner, _ = _ollama(ConnectionError("down"))
    with pytest.raises(ReasonerError):
        reasoner.decide(REQUEST)


def test_think_rejected_once_and_remembered():
    import ollama

    error = ollama.ResponseError('"m:1" does not support thinking', 400)
    reasoner, client = _ollama(error, "Red", json.dumps(VALID), think=True)
    reasoner.warm_up()
    reasoner.decide(REQUEST)
    assert [c["think"] for c in client.calls] == [True, None, None]


def test_warm_up():
    reasoner, client = _ollama("Red.")
    reasoner.warm_up()
    assert isinstance(client.calls[0]["messages"][0]["images"][0], bytes)
    with pytest.raises(ReasonerError, match="images"):
        _ollama("blue")[0].warm_up()


def test_resolve_model():
    cfg = _cfg(model="auto", candidates=["a:1", "b", "c:1"])
    client = FakeOllama(installed=["a:1", "b:latest", "c:1"], blind=["a:1"])
    assert resolve_model(cfg, client) == "b"
    assert resolve_model(_cfg(model="x:2"), client) == "x:2"
    with pytest.raises(ReasonerError):
        resolve_model(cfg, FakeOllama())


class FakeAnthropic:
    def __init__(self, *stops):
        self.stops = list(stops)
        self.calls: list[dict] = []
        self.messages = self

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        stop = self.stops.pop(0)
        return SimpleNamespace(
            stop_reason=stop,
            parsed_output=ReasonerOutput(**VALID) if stop == "end_turn" else None,
            usage=SimpleNamespace(input_tokens=11, output_tokens=7),
        )


def _anthropic(monkeypatch, *stops):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-only")
    client = FakeAnthropic(*stops)
    return AnthropicReasoner(_cfg(model="auto"), client), client


def test_anthropic_happy_path(monkeypatch):
    reasoner, client = _anthropic(monkeypatch, "end_turn")
    reply = reasoner.decide(REQUEST)
    assert reply.valid and reply.attempts == 1
    assert (reply.prompt_tokens, reply.output_tokens) == (11, 7)
    call = client.calls[0]
    assert call["model"] == "claude-opus-5-6"
    assert not {"temperature", "top_p", "top_k", "thinking"} & call.keys()
    assert [b["type"] for b in call["messages"][0]["content"]] == ["image", "image", "text"]


def test_anthropic_refusal_is_not_retried(monkeypatch):
    reasoner, client = _anthropic(monkeypatch, "refusal")
    reply = reasoner.decide(REQUEST)
    assert not reply.valid and reply.output.activity is Activity.UNCLEAR
    assert len(client.calls) == 1 and "refusal" in reply.raw


def test_anthropic_schema_failure_is_retried_once(monkeypatch):
    reasoner, client = _anthropic(
        monkeypatch, "schema_enforcement_failed", "schema_enforcement_failed"
    )
    reply = reasoner.decide(REQUEST)
    assert not reply.valid and reply.attempts == 2 and len(client.calls) == 2


def test_anthropic_needs_key_and_package(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ReasonerError, match="ANTHROPIC_API_KEY"):
        AnthropicReasoner(_cfg())
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-only")
    monkeypatch.setitem(sys.modules, "anthropic", None)
    with pytest.raises(ReasonerError, match="not installed"):
        AnthropicReasoner(_cfg())


def test_risk_for():
    assert risk_for(Activity.FORCING_DOOR, None) is RiskLevel.BREAK_IN
    assert risk_for(Activity.UNCLEAR, RiskLevel.SUSPICIOUS) is RiskLevel.SUSPICIOUS
    assert risk_for(Activity.UNCLEAR, None) is RiskLevel.NORMAL
    assert risk_for(Activity.NO_PERSON, RiskLevel.BREAK_IN) is RiskLevel.EMPTY
