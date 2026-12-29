"""Stage cache (spec 5.2): atomic JSON and JSONL files, plus a meta file with the hashes."""

import hashlib
import json
import os
import subprocess
import tempfile
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from doorwatch import paths
from doorwatch.schemas import Stage

_COMMANDS: dict[Stage, str] = {
    Stage.INGEST: "ingest",
    Stage.PERCEPTION: "perceive",
    Stage.CUES: "cues",
    Stage.REASONER: "reason",
    Stage.FUSION: "fuse",
    Stage.RENDER: "render",
}


class StageMeta(BaseModel):
    model_config = ConfigDict(extra="forbid")

    clip_id: str
    stage: str
    variant: str | None
    config_hash: str
    upstream_hash: str
    stage_hash: str
    git_sha: str
    created_at: str
    extra: dict[str, Any] = {}


def hash_obj(obj: Any) -> str:
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def combine_hash(*parts: str) -> str:
    return hash_obj(list(parts))


def _git(*args: str) -> str:
    done = subprocess.run(
        ["git", *args], cwd=paths.repo_root(), capture_output=True, text=True, check=True
    )
    return done.stdout.strip()


def git_sha() -> str:
    """HEAD, with `-dirty` when tracked files are modified, or "unknown" when git fails."""
    try:
        sha = _git("rev-parse", "HEAD")
        dirty = _git("status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{sha}-dirty" if dirty else sha


def _write_atomic(path: Path, text: str) -> None:
    paths.ensure_dir(path.parent)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def write_jsonl(path: Path, items: Iterable[BaseModel]) -> None:
    _write_atomic(path, "".join(f"{item.model_dump_json()}\n" for item in items))


def read_jsonl[T: BaseModel](path: Path, model: type[T]) -> list[T]:
    # Not splitlines(): U+2028 inside a JSON string is not a record break.
    lines = path.read_text(encoding="utf-8").split("\n")
    return [model.model_validate_json(line) for line in lines if line.strip()]


def write_json(path: Path, obj: Any) -> None:
    if isinstance(obj, BaseModel):
        obj = obj.model_dump(mode="json")
    _write_atomic(path, json.dumps(obj, indent=2, default=str) + "\n")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_meta(clip_id: str, stage: Stage | str, variant: str | None = None) -> StageMeta | None:
    path = paths.stage_meta_path(clip_id, Stage(stage), variant)
    if not path.is_file():
        return None
    return StageMeta.model_validate(read_json(path))


def write_meta(
    clip_id: str,
    stage: Stage | str,
    config_hash: str,
    upstream_hash: str,
    *,
    variant: str | None = None,
    extra: dict[str, Any] | None = None,
) -> StageMeta:
    stage = Stage(stage)
    meta = StageMeta(
        clip_id=clip_id,
        stage=stage.value,
        variant=variant,
        config_hash=config_hash,
        upstream_hash=upstream_hash,
        stage_hash=combine_hash(config_hash, upstream_hash),
        git_sha=git_sha(),
        created_at=datetime.now(UTC).isoformat(),
        extra=extra or {},
    )
    write_json(paths.stage_meta_path(clip_id, stage, variant), meta)
    return meta


def is_fresh(
    clip_id: str,
    stage: Stage | str,
    config_hash: str,
    upstream_hash: str,
    *,
    variant: str | None = None,
    outputs: Sequence[Path] = (),
) -> bool:
    meta = read_meta(clip_id, stage, variant)
    return (
        meta is not None
        and meta.config_hash == config_hash
        and meta.upstream_hash == upstream_hash
        and all(path.exists() for path in outputs)
    )


def upstream_hash(clip_id: str, stage: Stage | str, variant: str | None = None) -> str:
    """The `stage_hash` stored for `stage`, which the next stage records as its upstream."""
    stage = Stage(stage)
    meta = read_meta(clip_id, stage, variant)
    if meta is None:
        where = f" (variant {variant})" if variant else ""
        raise FileNotFoundError(
            f"no {stage.value} output for clip {clip_id}{where}: "
            f"run `doorwatch {_COMMANDS[stage]}` first"
        )
    return meta.stage_hash
