from pathlib import Path

import pytest

from doorwatch import paths
from doorwatch.config import apply_overrides
from doorwatch.io import cache, video
from doorwatch.io.fetch import sha256_file
from doorwatch.io.ingest import is_cached, load_ingest, run_ingest
from doorwatch.io.manifest import ClipSource, Zones
from doorwatch.schemas import Stage


def _write(path: Path, frames) -> None:
    with video.VideoWriter(path, 320, 180, 10) as writer:
        for frame in frames:
            writer.write(frame)


@pytest.fixture
def clip(tmp_path: Path, make_frames) -> ClipSource:
    raw = tmp_path / "raw" / "a.mp4"
    _write(raw, make_frames(20))
    return ClipSource(
        id="a",
        file=str(raw),
        page=None,
        download=None,
        licence="test",
        licence_checked=None,
        publish_ok=False,
        sha256=None,
        staged=True,
        camera="static",
        baked_overlay=False,
        use_range_s=None,
        zones=Zones(entry=None, lock=None),
    )


def _forbid_ffmpeg(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_: object, **__: object):
        raise AssertionError("ffmpeg was called")

    monkeypatch.setattr(video, "ingest", fail)


def test_first_run_writes_outputs_and_loads_back(cfg, clip) -> None:
    record = run_ingest(clip, cfg)
    assert paths.source_video_path("a").is_file()
    assert paths.stage_path("a", Stage.INGEST, "json").is_file()
    assert record.video.n_frames == 20
    assert record.raw_sha256 == sha256_file(Path(clip.file))
    meta = cache.read_meta("a", Stage.INGEST)
    assert meta is not None and meta.upstream_hash == record.raw_sha256
    assert load_ingest("a") == record


def test_second_run_is_cached_and_force_reruns(cfg, clip, monkeypatch) -> None:
    assert not is_cached(clip, cfg)
    record = run_ingest(clip, cfg)
    assert is_cached(clip, cfg)
    _forbid_ffmpeg(monkeypatch)
    assert run_ingest(clip, cfg) == record
    with pytest.raises(AssertionError, match="ffmpeg was called"):
        run_ingest(clip, cfg, force=True)


def test_use_range_invalidates(cfg, clip) -> None:
    run_ingest(clip, cfg)
    cut = clip.model_copy(update={"use_range_s": (0.0, 1.0)})
    assert not is_cached(cut, cfg)
    assert run_ingest(cut, cfg).video.n_frames == 10


def test_config_change_invalidates(cfg, clip) -> None:
    run_ingest(clip, cfg)
    assert not is_cached(clip, apply_overrides(cfg, {"ingest.crf": 30}))


def test_changed_raw_file_invalidates(cfg, clip, make_frames) -> None:
    run_ingest(clip, cfg)
    _write(Path(clip.file), make_frames(12))
    assert not is_cached(clip, cfg)
    assert run_ingest(clip, cfg).video.n_frames == 12


def test_missing_raw_file(cfg, clip) -> None:
    Path(clip.file).unlink()
    with pytest.raises(FileNotFoundError, match=r"clip a .*doorwatch fetch.*data/raw/"):
        run_ingest(clip, cfg)


def test_load_ingest_missing() -> None:
    with pytest.raises(FileNotFoundError, match="doorwatch ingest"):
        load_ingest("nothing")
