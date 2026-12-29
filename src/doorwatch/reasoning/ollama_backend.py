"""Local vision model through Ollama. No video leaves the machine."""

import io
import json
import logging
from typing import Any

from PIL import Image, ImageDraw
from pydantic import ValidationError

from doorwatch.config import ReasonerConfig
from doorwatch.reasoning.base import (
    ReasonerError,
    ReasonerReply,
    ReasonerRequest,
    unclear_output,
)
from doorwatch.reasoning.prompts import reasoner_schema
from doorwatch.schemas import ReasonerOutput

log = logging.getLogger(__name__)

_EVIDENCE_MAX = 160
_SMOKE_PROMPT = "What colour is the circle in this image? Answer in one word."
_RETRY_SEPARATOR = "\n\n--- retry ---\n\n"


def parse_reply(raw: str) -> ReasonerOutput:
    """Light cleaning, then strict validation. Raises `ValueError` with a short message."""
    # Starting at the first brace drops code fences and prose around the object.
    start = raw.find("{")
    if start < 0:
        raise ValueError("no JSON object in the answer")
    try:
        data, _ = json.JSONDecoder().raw_decode(raw, start)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc.msg}") from None

    if isinstance(data.get("evidence"), str):
        data["evidence"] = data["evidence"][:_EVIDENCE_MAX]
    cues = data.get("visible_cues")
    if isinstance(cues, list):
        data["visible_cues"] = [cue for i, cue in enumerate(cues) if cue not in cues[:i]]
    try:
        return ReasonerOutput.model_validate_json(json.dumps(data), strict=True)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(map(str, error['loc']))}: {error['msg']}" for error in exc.errors()
        )
        raise ValueError(problems) from None


def smoke_image() -> bytes:
    """A large red circle on white."""
    image = Image.new("RGB", (384, 384), "white")
    ImageDraw.Draw(image).ellipse((48, 48, 336, 336), fill=(220, 0, 0))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _transport_errors() -> tuple[type[Exception], ...]:
    import httpx
    import ollama

    return (ConnectionError, httpx.HTTPError, ollama.ResponseError, ollama.RequestError)


def resolve_model(cfg: ReasonerConfig, client: Any) -> str:
    """`cfg.model`, or for "auto" the first installed candidate that can see."""
    if cfg.model != "auto":
        return cfg.model
    try:
        installed = {entry.model for entry in client.list().models}
        for name in cfg.candidates:
            # Ollama lists an untagged model as name:latest.
            tagged = name if ":" in name else f"{name}:latest"
            if tagged in installed and "vision" in (client.show(tagged).capabilities or []):
                return name
    except _transport_errors() as exc:
        raise ReasonerError(f"Ollama is not answering: {exc}") from exc
    raise ReasonerError(f"no installed vision model among: {', '.join(cfg.candidates)}")


class OllamaReasoner:
    backend = "ollama"
    is_local = True

    def __init__(self, cfg: ReasonerConfig, client: Any = None) -> None:
        if client is None:
            import ollama

            client = ollama.Client(timeout=cfg.timeout_s)
        self._cfg = cfg
        self._client = client
        self._think: bool | None = cfg.think
        self._schema = reasoner_schema()
        self.model = cfg.model  # "auto" is resolved on the first use

    def warm_up(self) -> None:
        """Vision smoke test (spec 8.3). It also loads the model."""
        message = {"role": "user", "content": _SMOKE_PROMPT, "images": [smoke_image()]}
        answer = self._chat([message]).message.content or ""
        if "red" not in answer.lower():
            raise ReasonerError(
                f"{self.model} does not seem to receive images: asked for the colour of a "
                f"red circle, it answered {answer[:80]!r}"
            )

    def decide(self, request: ReasonerRequest) -> ReasonerReply:
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": request.prompt, "images": list(request.images)}
        ]
        answers: list[str] = []
        attempts = 0
        while True:
            attempts += 1
            response = self._chat(messages, format=self._schema)
            answer = response.message.content or ""
            answers.append(answer)
            try:
                output, valid = parse_reply(answer), True
                break
            except ValueError as exc:
                log.warning("invalid answer from %s: %s", self.model, exc)
                if attempts > self._cfg.max_retries:
                    output, valid = unclear_output(), False
                    break
                messages = [
                    *messages,
                    {"role": "assistant", "content": answer},
                    {
                        "role": "user",
                        "content": f"That answer was invalid: {exc}. Reply again with JSON only, "
                        "matching the schema.",
                    },
                ]
        return ReasonerReply(
            output=output,
            raw=_RETRY_SEPARATOR.join(answers),
            attempts=attempts,
            valid=valid,
            prompt_tokens=response.prompt_eval_count,
            output_tokens=response.eval_count,
        )

    def _chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        if self.model == "auto":
            self.model = resolve_model(self._cfg, self._client)
        try:
            return self._client.chat(
                model=self.model,
                messages=messages,
                options={"temperature": self._cfg.temperature},
                think=self._think,
                keep_alive=self._cfg.keep_alive,
                **kwargs,
            )
        except _transport_errors() as exc:
            # A model without a thinking mode rejects `think`: leave it out from now on.
            if self._think is not None and "does not support thinking" in str(exc):
                log.info("%s has no thinking mode, not sending `think`", self.model)
                self._think = None
                return self._chat(messages, **kwargs)
            raise ReasonerError(f"Ollama call failed: {type(exc).__name__}: {exc}") from exc
