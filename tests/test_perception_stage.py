"""The perception stage with a scripted backend: no weights, no model."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from doorwatch import paths
from doorwatch.config import apply_overrides
from doorwatch.io import cache, video
from doorwatch.io.ingest import run_ingest
from doorwatch.io.manifest import ClipSource, Zones
from doorwatch.perception import base, stage
from doorwatch.perception.base import PoseResult
from doorwatch.schemas import Stage

N_FRAMES, FPS, WIDTH, HEIGHT = 30, 10, 320, 180


class FakeBackend:
    name = "rfdetr_keypoint"
    model_id = "fake"

    def __init__(self, results: Sequence[PoseResult], device: str = "cpu") -> None:
        self.results = list(results)
        self.device = device
        self.calls = 0
        self._next = 0

    def predict(self, frames: Sequence[np.ndarray]) -> list[PoseResult]:
        self.calls += 1
        out = [self.results[(self._next + k) % len(self.results)] for k in range(len(frames))]
        self._next += len(frames)
        return out


@pytest.fixture
def clip(tmp_path: Path, make_frames, cfg) -> ClipSource:
    raw = tmp_path / "raw.mp4"
    with video.VideoWriter(raw, WIDTH, HEIGHT, FPS) as writer:
        for frame in make_frames(N_FRAMES):
            writer.write(frame)
    source = ClipSource(
        id="synthetic",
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
    run_ingest(source, cfg)
    return source


@pytest.fixture
def script(standing_kpts) -> list[PoseResult]:
    """A noisy person standing still in frames 0..19, nobody afterwards."""
    rng = np.random.default_rng(0)
    results = []
    for i in range(N_FRAMES):
        if i >= 20:
            results.append(PoseResult.empty())
            continue
        kpts = np.array(standing_kpts(160, 170, 140))
        xy = kpts[:, :2] + rng.normal(0, 2.0, (17, 2))
        results.append(PoseResult.create([[120, 30, 200, 175]], [0.9], xy[None], kpts[None, :, 2]))
    return results


def test_run_cache_and_force(clip, cfg, script) -> None:
    first = FakeBackend(script)
    summary = stage.run_perception(clip, cfg, backend=first)
    assert first.calls == 4  # 30 frames in batches of 8
    assert paths.detections_path(clip.id).is_file()
    assert not summary.detection_cached and not summary.tracking_cached
    assert (summary.n_frames, summary.fps, summary.n_tracks) == (N_FRAMES, FPS, 1)
    assert (summary.backend, summary.model_id, summary.device) == (first.name, "fake", "cpu")
    frames = stage.load_perception(clip.id)
    assert [f.t for f in frames] == [i / FPS for i in range(N_FRAMES)]
    assert [f.frame_idx for f in frames] == list(range(N_FRAMES))
    with_person = sum(bool(f.persons) for f in frames)
    assert 15 <= with_person < N_FRAMES
    assert summary.frames_with_person == summary.frames_with_skeleton == with_person
    assert summary.skeleton_frame_share == with_person / N_FRAMES
    assert 0 < summary.jitter_smooth_px < summary.jitter_raw_px
    assert stage.load_summary(clip.id) == summary

    second = FakeBackend(script)
    cached = stage.run_perception(clip, cfg, backend=second)
    assert second.calls == 0 and cached.detection_cached and cached.tracking_cached

    tuned = apply_overrides(cfg, {"perception.one_euro.beta": 0.5})
    retracked = stage.run_perception(clip, tuned, backend=second)
    assert second.calls == 0
    assert retracked.detection_cached and not retracked.tracking_cached

    stricter = apply_overrides(tuned, {"perception.det_threshold": 0.6})
    redetected = stage.run_perception(clip, stricter, backend=second)
    assert second.calls == 4 and not redetected.detection_cached

    forced = stage.run_perception(clip, stricter, backend=second, force=True)
    assert second.calls == 8
    assert not forced.detection_cached and not forced.tracking_cached


def test_provisional_is_written_and_old_tracking_reruns(clip, cfg, script) -> None:
    summary = stage.run_perception(clip, cfg, backend=FakeBackend(script))
    frames = stage.load_perception(clip.id)
    assert [p.track_id for p in frames[0].provisional] == [0]
    assert frames[0].persons == []
    assert summary.frames_with_person == sum(bool(f.persons) for f in frames)

    meta_path = paths.stage_meta_path(clip.id, Stage.PERCEPTION)
    meta = cache.read_json(meta_path)
    del meta["extra"]["tracking_version"]  # as written before the field existed
    cache.write_json(meta_path, meta)
    again = stage.run_perception(clip, cfg, backend=FakeBackend(script))
    assert again.detection_cached and not again.tracking_cached
    assert cache.read_json(meta_path)["stage_hash"] == meta["stage_hash"]


def test_explicit_device_reruns_only_when_it_differs(clip, cfg, script) -> None:
    stage.run_perception(clip, cfg, backend=FakeBackend(script, device="mps"))
    same = FakeBackend(script)
    stage.run_perception(clip, apply_overrides(cfg, {"perception.device": "mps"}), backend=same)
    assert same.calls == 0
    stage.run_perception(clip, apply_overrides(cfg, {"perception.device": "cpu"}), backend=same)
    assert same.calls == 4


def test_cached_run_needs_no_backend(clip, cfg, script, monkeypatch) -> None:
    stage.run_perception(clip, cfg, backend=FakeBackend(script))
    monkeypatch.setattr(stage, "make_backend", lambda *a: pytest.fail("backend loaded"))
    assert stage.run_perception(clip, cfg).tracking_cached


def test_load_before_run() -> None:
    with pytest.raises(FileNotFoundError, match="doorwatch perceive"):
        stage.load_perception("nothing")
    with pytest.raises(FileNotFoundError, match="doorwatch perceive"):
        stage.load_summary("nothing")


def test_debug_outputs(clip, cfg, script) -> None:
    stage.run_perception(clip, cfg, backend=FakeBackend(script))
    movie = video.probe(stage.write_debug_video(clip, cfg), count_frames=True)
    assert (movie.n_frames, movie.fps) == (N_FRAMES, FPS)
    with Image.open(stage.write_debug_sheet(clip, cfg)) as sheet:
        assert sheet.format == "JPEG"
        assert sheet.size == (1920, 2 * round(HEIGHT * 640 / WIDTH))


@pytest.mark.parametrize(
    ("cpu_s", "mps_s", "shift", "chosen"),
    [(0.02, 0.0, 1.0, "mps"), (0.02, 0.0, 5.0, "cpu"), (0.0, 0.02, 1.0, "cpu")],
)
def test_benchmark(clip, cfg, script, monkeypatch, cpu_s, mps_s, shift, chosen) -> None:
    import time

    monkeypatch.setattr(stage, "pick_device", lambda requested: "mps")
    person = script[0]
    moved = PoseResult.create(
        person.xyxy, person.det_conf, person.kpts_xy + [shift, 0], person.kpts_conf
    )

    class Timed(FakeBackend):
        def predict(self, frames):
            time.sleep(cpu_s if self.device == "cpu" else mps_s)
            return super().predict(frames)

    def make(_cfg, device):
        return Timed([person if device == "cpu" else moved], device)

    result = stage.benchmark_devices(clip, cfg, make=make)
    assert result.chosen == chosen
    assert set(result.fps) == {"cpu", "mps"}
    assert result.median_kpt_diff_px == pytest.approx(shift, abs=1e-4)
    assert result.n_compared == 17 * 20
    assert paths.device_benchmark_path().is_file()


def test_ultralytics_missing(cfg) -> None:
    import importlib.util

    if importlib.util.find_spec("ultralytics"):
        pytest.skip("the yolo extra is installed")
    yolo = apply_overrides(cfg, {"perception.backend": "ultralytics_pose"})
    with pytest.raises(ImportError, match="uv sync --extra yolo"):
        base.make_backend(yolo.perception, "cpu")
