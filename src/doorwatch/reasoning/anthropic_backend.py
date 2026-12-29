"""Optional cloud comparison (spec 3.6). Frames leave the machine with this backend."""

import base64
import logging
import os
from typing import Any

from pydantic import ValidationError

from doorwatch.config import ReasonerConfig
from doorwatch.reasoning.base import (
    ReasonerError,
    ReasonerReply,
    ReasonerRequest,
    unclear_output,
)
from doorwatch.schemas import ReasonerOutput

log = logging.getLogger(__name__)

_DEFAULT_MODEL = "claude-opus-5-6"
_MAX_TOKENS = 16000


class AnthropicReasoner:
    backend = "anthropic"
    is_local = False

    def __init__(self, cfg: ReasonerConfig, client: Any = None) -> None:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise ReasonerError("ANTHROPIC_API_KEY is not set")
        self._transport_errors: tuple[type[Exception], ...] = ()
        if client is None:
            try:
                import anthropic
            except ImportError as exc:
                raise ReasonerError(
                    "the anthropic package is not installed: run `uv sync --extra cloud`"
                ) from exc
            client = anthropic.Anthropic(timeout=cfg.timeout_s)
            self._transport_errors = (anthropic.AnthropicError,)
        self._client = client
        self._max_retries = cfg.max_retries
        self.model = _DEFAULT_MODEL if cfg.model == "auto" else cfg.model

    def warm_up(self) -> None:
        """Nothing: there is no free call to waste."""

    def decide(self, request: ReasonerRequest) -> ReasonerReply:
        content: list[dict[str, Any]] = [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/jpeg",
                    "data": base64.standard_b64encode(image).decode("ascii"),
                },
            }
            for image in request.images
        ]
        content.append({"type": "text", "text": request.prompt})

        failures: list[str] = []
        prompt_tokens: int | None = None
        output_tokens: int | None = None
        attempts = 0
        while attempts <= self._max_retries:
            attempts += 1
            try:
                # No refusal fallbacks on purpose: a comparison row must be produced by
                # exactly one model.
                response = self._client.messages.parse(
                    model=self.model,
                    max_tokens=_MAX_TOKENS,
                    output_config={"effort": "medium"},
                    messages=[{"role": "user", "content": content}],
                    output_format=ReasonerOutput,
                )
            except ValidationError as exc:
                # `parse` raises before returning, so there is no usage to read.
                log.info("anthropic call: answer did not validate, token usage unavailable")
                prompt_tokens = output_tokens = None
                failures.append(f"validation error: {exc}")
                continue
            except self._transport_errors as exc:
                raise ReasonerError(f"Anthropic call failed: {exc}") from exc

            prompt_tokens = response.usage.input_tokens
            output_tokens = response.usage.output_tokens
            log.info(
                "anthropic call: %s input tokens, %s output tokens", prompt_tokens, output_tokens
            )
            stop = response.stop_reason
            output = response.parsed_output if stop == "end_turn" else None
            if output is not None:
                return ReasonerReply(
                    output, output.model_dump_json(), attempts, True, prompt_tokens, output_tokens
                )
            failures.append(f"stop_reason: {stop}")
            if stop not in ("end_turn", "schema_enforcement_failed"):
                break
        return ReasonerReply(
            unclear_output(),
            "\n\n--- retry ---\n\n".join(failures),
            attempts,
            False,
            prompt_tokens,
            output_tokens,
        )
