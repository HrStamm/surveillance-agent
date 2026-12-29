"""The prompt template and the output schema that goes with it."""

import json
import re
from pathlib import Path
from typing import Any

from doorwatch.schemas import ReasonerOutput


def load_template(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def reasoner_schema() -> dict[str, Any]:
    """JSON schema of `ReasonerOutput` with every local `$ref` inlined."""
    schema = ReasonerOutput.model_json_schema()
    defs = schema.pop("$defs", {})

    def inline(node: Any) -> Any:
        if isinstance(node, list):
            return [inline(item) for item in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            siblings = {k: v for k, v in node.items() if k != "$ref"}
            return inline({**defs[node["$ref"].rsplit("/", 1)[-1]], **siblings})
        return {key: inline(value) for key, value in node.items()}

    return inline(schema)


def fill(
    template: str, *, n_frames: int, window_s: float, cue_hints: str, schema: dict[str, Any]
) -> str:
    """Replace the four placeholders. Not `str.format`: the schema contains braces."""
    values = {
        "{n_frames}": str(n_frames),
        "{window_s}": f"{window_s:.1f}",
        "{cue_hints}": cue_hints,
        "{schema}": json.dumps(schema),
    }
    for placeholder in values:
        if placeholder not in template:
            raise ValueError(f"prompt template has no {placeholder} placeholder")
    pattern = "|".join(map(re.escape, values))
    return re.sub(pattern, lambda match: values[match.group()], template)
