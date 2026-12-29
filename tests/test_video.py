import subprocess
from pathlib import Path

import numpy as np
import pytest

from doorwatch.io import video


def _write(path: Path, frames: list[np.ndarray], fps: float | str = 25.0) -> Path:
    height, width = frames[0].shape[:2]
    with video.VideoWriter(path, width, height, fps) as writer:
        for frame in frames:
            writer.write(frame)
    return path


def _ffmpeg(*args: str) -> None:
    subprocess.run([video.ffmpeg_exe(), "-v", "error", "-y", *args], check=True)


def _is_red(patch: np.ndarray) -> bool:
    red, green, blue = patch.reshape(-1, 3).mean(axis=0)
    return red > 200 and green < 60 and blue < 60


@pytest.fixture
def clip(tmp_path: Path, make_frames) -> Path:
    return _write(tmp_path / "clip.mp4", make_frames(30))


@pytest.mark.parametrize("use_ffprobe", [True, False])
def test_probe(clip: Path, monkeypatch: pytest.MonkeyPatch, use_ffprobe: bool):
    if not use_ffprobe:
        monkeypatch.setattr(video, "ffprobe_exe", lambda: None)
    info = video.probe(clip, count_frames=True)
    assert (info.width, info.height, info.n_frames) == (320, 180, 30)
    assert (info.fps, info.fps_fraction) == (25.0, "25/1")
    assert info.duration_s == pytest.approx(1.2, abs=0.05)
    assert (info.codec, info.pix_fmt, info.rotation) == ("h264", "yuv420p", 0)
    assert not info.has_audio
    assert not info.variable_frame_rate


def test_writer_leaves_only_the_final_file(clip: Path):
    assert list(clip.parent.iterdir()) == [clip]


def test_writer_discards_the_file_on_error(tmp_path: Path, make_frames):
    with pytest.raises(KeyError), video.VideoWriter(tmp_path / "x.mp4", 320, 180, 25) as writer:
        writer.write(make_frames(1)[0])
        raise KeyError("boom")
    assert list(tmp_path.iterdir()) == []


def test_writer_rejects_wrong_shape(tmp_path: Path):
    writer = video.VideoWriter(tmp_path / "x.mp4", 320, 180, 25)
    with pytest.raises(ValueError, match="shape"):
        writer.write(np.zeros((180, 300, 3), dtype=np.uint8))
    with pytest.raises(RuntimeError, match="no frames"):
        writer.close()
    assert list(tmp_path.iterdir()) == []


def test_iter_frames(clip: Path):
    frames = list(video.iter_frames(clip))
    assert len(frames) == 30
    assert all(f.shape == (180, 320, 3) and f.dtype == np.uint8 for f in frames)
    tail = list(video.iter_frames(clip, start_frame=27))
    assert len(tail) == 3
    assert np.array_equal(tail[0], frames[27])
    part = list(video.iter_frames(clip, start_frame=5, max_frames=4))
    assert len(part) == 4
    assert np.array_equal(part[-1], frames[8])


def test_closing_early_reaps_ffmpeg(clip: Path, monkeypatch: pytest.MonkeyPatch):
    started: list[subprocess.Popen] = []

    class Recording(subprocess.Popen):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            started.append(self)

    frames = video.iter_frames(clip)
    monkeypatch.setattr(video.subprocess, "Popen", Recording)
    next(frames)
    frames.close()
    assert started
    assert all(process.returncode is not None for process in started)


def test_colour_order(clip: Path):
    assert _is_red(video.read_frame(clip, 0)[2:12, 2:12])


def test_read_frame_matches_iter_frames(clip: Path):
    frames = list(video.iter_frames(clip))
    for index in (0, 15, 29):
        difference = np.abs(video.read_frame(clip, index).astype(int) - frames[index]).mean()
        assert difference < 2
    picked = video.read_frames(clip, [29, 0, 29])
    assert [np.array_equal(a, frames[i]) for a, i in zip(picked, [29, 0, 29], strict=True)] == [
        True
    ] * 3
    with pytest.raises(IndexError):
        video.read_frame(clip, 30)


def test_ingest_downscales(tmp_path: Path, make_frames):
    src = _write(tmp_path / "src.mp4", make_frames(5, 1280, 720))
    info = video.ingest(src, tmp_path / "out" / "source.mp4", max_long_side_px=640)
    assert (info.width, info.height, info.n_frames) == (640, 360, 5)
    assert list((tmp_path / "out").iterdir()) == [tmp_path / "out" / "source.mp4"]


def test_ingest_makes_sizes_even(tmp_path: Path, make_frames):
    src = _write(tmp_path / "src.mp4", make_frames(3))
    info = video.ingest(src, tmp_path / "out.mp4", max_long_side_px=222)  # 222x124.875
    assert (info.width, info.height) == (222, 124)


def test_ingest_range(tmp_path: Path, make_frames):
    frames = make_frames(30)
    src = _write(tmp_path / "src.mp4", frames)
    info = video.ingest(src, tmp_path / "out.mp4", use_range_s=(0.4, 0.8))
    assert abs(info.n_frames - 10) <= 1
    assert info.duration_s == pytest.approx(info.n_frames / 25, abs=0.001)  # starts at t = 0
    first = video.read_frame(tmp_path / "out.mp4", 0).astype(int)
    assert np.abs(first - frames[10]).mean() < np.abs(first - frames[9]).mean()


@pytest.mark.parametrize("fps", ["25/2", "24000/1001"])
def test_ingest_keeps_the_rate(tmp_path: Path, make_frames, fps: str):
    src = _write(tmp_path / "src.mp4", make_frames(10), fps=fps)
    info = video.ingest(src, tmp_path / "out.mp4")
    assert (info.fps_fraction, info.n_frames) == (fps, 10)


def test_ingest_drops_audio(tmp_path: Path, clip: Path):
    loud = tmp_path / "loud.mp4"
    _ffmpeg("-i", str(clip), "-f", "lavfi", "-i", "sine=duration=1.2", "-c:v", "copy", str(loud))
    assert video.probe(loud).has_audio
    assert not video.ingest(loud, tmp_path / "out.mp4").has_audio


def test_ingest_applies_rotation(tmp_path: Path, clip: Path):
    turned = tmp_path / "turned.mp4"
    _ffmpeg("-display_rotation", "90", "-i", str(clip), "-c", "copy", str(turned))
    info = video.probe(turned)
    assert (info.width, info.height, info.rotation) == (180, 320, 90)
    out = video.ingest(turned, tmp_path / "out.mp4")
    assert (out.width, out.height, out.rotation) == (180, 320, 0)
    # 90 degrees counter-clockwise moves the top left patch to the bottom left.
    assert _is_red(video.read_frame(tmp_path / "out.mp4", 0)[-12:-2, 2:12])


def test_ingest_squares_pixels(tmp_path: Path, clip: Path):
    wide = tmp_path / "wide.mp4"
    _ffmpeg("-i", str(clip), "-vf", "setsar=2", str(wide))
    assert (video.probe(wide).width, video.probe(wide).height) == (640, 180)
    assert video.read_frame(wide, 0).shape == (180, 640, 3)
    out = video.ingest(wide, tmp_path / "out.mp4")
    assert (out.width, out.height) == (640, 180)


def test_resize_long_side():
    frame = np.zeros((180, 320, 3), dtype=np.uint8)
    assert video.resize_long_side(frame, 160).shape == (90, 160, 3)
    assert video.resize_long_side(frame, 640).shape == frame.shape
