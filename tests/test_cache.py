from pathlib import Path

import pytest

from doorwatch import paths
from doorwatch.io import cache
from doorwatch.schemas import CueEvent, CueName, Stage

EVENTS = [
    CueEvent(t=0.5, track_id=1, cue=CueName.DWELL, active=True, value=8.0),
    CueEvent(t=1.0, track_id=None, cue=CueName.MOTION_NO_PERSON, active=False),
]


def test_round_trips_and_atomic_write(tmp_path: Path) -> None:
    jsonl = tmp_path / "new" / "cues.jsonl"
    cache.write_jsonl(jsonl, EVENTS)
    cache.write_jsonl(jsonl, iter(EVENTS))
    assert cache.read_jsonl(jsonl, CueEvent) == EVENTS
    doc = tmp_path / "new" / "doc.json"
    cache.write_json(doc, {"name": "æøå", "n": [1, 2]})
    assert cache.read_json(doc) == {"name": "æøå", "n": [1, 2]}
    assert sorted(p.name for p in jsonl.parent.iterdir()) == ["cues.jsonl", "doc.json"]


def test_failed_write_keeps_the_old_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    doc = tmp_path / "doc.json"
    cache.write_json(doc, 1)

    def boom(*_: object) -> None:
        raise OSError("disk")

    monkeypatch.setattr(cache.os, "replace", boom)
    with pytest.raises(OSError):
        cache.write_json(doc, 2)
    assert cache.read_json(doc) == 1
    assert [p.name for p in tmp_path.iterdir()] == ["doc.json"]


def test_is_fresh(tmp_path: Path) -> None:
    output = tmp_path / "cues.jsonl"
    assert not cache.is_fresh("a", Stage.CUES, "c", "u")
    meta = cache.write_meta("a", "cues", "c", "u", extra={"n": 1})
    assert meta.stage_hash == cache.combine_hash("c", "u")
    assert cache.read_meta("a", Stage.CUES) == meta
    assert cache.upstream_hash("a", "cues") == meta.stage_hash
    assert cache.is_fresh("a", "cues", "c", "u")
    assert not cache.is_fresh("a", "cues", "c2", "u")
    assert not cache.is_fresh("a", "cues", "c", "u2")
    assert not cache.is_fresh("a", "cues", "c", "u", outputs=[output])
    output.write_text("")
    assert cache.is_fresh("a", "cues", "c", "u", outputs=[output])


def test_variants_are_separate() -> None:
    cache.write_meta("a", Stage.REASONER, "c", "u", variant="rules")
    assert cache.read_meta("a", Stage.REASONER) is None
    assert cache.is_fresh("a", Stage.REASONER, "c", "u", variant="rules")
    assert paths.stage_meta_path("a", Stage.REASONER, "rules").is_file()


def test_upstream_hash_says_what_to_run() -> None:
    with pytest.raises(FileNotFoundError, match="perception.*clip_x.*doorwatch perceive"):
        cache.upstream_hash("clip_x", Stage.PERCEPTION)


def test_hash_obj_ignores_key_order() -> None:
    assert cache.hash_obj({"a": 1, "b": 2}) == cache.hash_obj({"b": 2, "a": 1})
    assert cache.combine_hash("ab", "c") != cache.combine_hash("a", "bc")


def test_git_sha(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert cache.git_sha()
    monkeypatch.setenv("DOORWATCH_ROOT", str(tmp_path / "missing"))
    assert cache.git_sha() == "unknown"
