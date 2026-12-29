import ast
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from doorwatch import paths
from doorwatch.io.manifest import (
    ClipSource,
    Manifest,
    holdout_ids,
    load_manifest,
    problems,
    select_sources,
)

FORBIDDEN_NAMES = {
    "ClipEntry",
    "Manifest",
    "Expected",
    "load_manifest",
    "select_sources",
    "holdout_ids",
}


def _entry(clip_id: str = "a", split: str = "dev", **changes: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": clip_id,
        "file": f"data/raw/{clip_id}.mp4",
        "source": {
            "page": None,
            "download": None,
            "licence": "owner",
            "licence_checked": None,
            "publish_ok": True,
            "sha256": None,
        },
        "staged": True,
        "camera": "static",
        "baked_overlay": False,
        "use_range_s": None,
        "zones": {"entry": None, "lock": None},
        "split": split,
        "expected": {"max_state": "ALERT", "evident_at_s": None, "labelled_by": "test"},
    }
    return entry | changes


def _manifest(*entries: dict[str, Any]) -> Manifest:
    return Manifest.model_validate({"clips": list(entries)})


def test_real_manifest_loads() -> None:
    manifest = load_manifest()
    ids = [c.id for c in manifest.clips]
    assert ids and len(ids) == len(set(ids))
    for clip in manifest.clips:
        assert clip.source.licence and clip.source.licence_checked is not None


def test_clip_source_has_no_answers() -> None:
    assert not {"expected", "split", "notes"} & set(ClipSource.model_fields)
    source = _manifest(_entry()).get("a").to_source()
    with pytest.raises(ValidationError):
        ClipSource.model_validate(source.model_dump() | {"expected": {}})
    with pytest.raises(ValidationError):
        source.camera = "moving"


def test_select_sources() -> None:
    manifest = _manifest(_entry("a"), _entry("b", "holdout"), _entry("c"))

    def ids(**kwargs: Any) -> list[str]:
        return [s.id for s in select_sources(manifest, **kwargs)]

    assert ids() == ["a", "c"]
    assert ids(split="holdout") == ["b"]
    assert ids(split="all") == ["a", "b", "c"]
    assert ids(clip_ids=["c", "b"]) == ["b", "c"]
    assert holdout_ids(manifest) == {"b"}
    with pytest.raises(KeyError, match="nope"):
        ids(clip_ids=["nope"])


@pytest.mark.parametrize(
    "entries",
    [
        [_entry("a"), _entry("a")],
        [_entry(zones={"entry": [[0, 0], [1, 1]], "lock": None})],
        [_entry(use_range_s=[3.0, 3.0])],
        [_entry(use_range_s=[-1.0, 3.0])],
        [_entry(camera="drone")],
    ],
)
def test_bad_manifests_are_rejected(entries: list[dict[str, Any]]) -> None:
    with pytest.raises(ValidationError):
        _manifest(*entries)


def test_problems(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DOORWATCH_ROOT", str(tmp_path))
    found = "\n".join(problems(_manifest(_entry())))
    for text in ("file missing", "without evident_at_s", "licence_checked", "entry zone"):
        assert text in found


def _leaks(source: str, name: str) -> list[str]:
    """Places where `source` could reach the manifest's answers, as `file:line: what`."""
    tree = ast.parse(source)
    called = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import | ast.ImportFrom):
            for alias in node.names:
                if alias.name in FORBIDDEN_NAMES:
                    found.append(f"{name}:{node.lineno}: imports {alias.name}")
        elif isinstance(node, ast.Attribute):
            # The forbidden names too, so `manifest.load_manifest()` does not slip through.
            if (
                node.attr == "expected"
                or node.attr in FORBIDDEN_NAMES
                or (node.attr == "split" and id(node) not in called)
            ):
                found.append(f"{name}:{node.lineno}: accesses .{node.attr}")
    return found


def test_pipeline_stages_cannot_read_expected_or_split() -> None:
    package = paths.repo_root() / "src" / "doorwatch"
    found: list[str] = []
    for path in sorted(package.rglob("*.py")):
        relative = path.relative_to(package)
        if relative.as_posix() in ("io/manifest.py", "cli.py") or relative.parts[0] == "eval":
            continue
        found += _leaks(path.read_text(encoding="utf-8"), str(path))
    assert not found, "\n".join(found)


def test_guard_scanner_catches_leaks() -> None:
    bad = (
        "from doorwatch.io.manifest import load_manifest\n"
        "x = entry.expected\n"
        "y = entry.split\n"
        "z = manifest.load_manifest()\n"
    )
    assert [leak.split(":")[1] for leak in _leaks(bad, "f")] == ["1", "2", "3", "4"]
    assert not _leaks("parts = text.split(',')\n", "f")


def test_no_clip_id_in_source_or_prompts() -> None:
    raw = yaml.safe_load(paths.manifest_path().read_text(encoding="utf-8"))
    ids = [c["id"] for c in raw["clips"]]
    found: list[str] = []
    for folder in (paths.repo_root() / "src", paths.prompts_dir()):
        for path in folder.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts:
                text = path.read_bytes()
                found += [f"{path}: {i}" for i in ids if i.encode() in text]
    assert not found, "\n".join(found)
