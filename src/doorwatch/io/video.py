"""Everything that touches video files. All reading and writing goes through ffmpeg pipes.

Frames are RGB ``uint8`` arrays of shape (H, W, 3).
"""

import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from collections.abc import Iterator, Sequence
from fractions import Fraction
from pathlib import Path
from types import TracebackType
from typing import IO, Self

import cv2
import numpy as np
from pydantic import BaseModel

log = logging.getLogger(__name__)

_STDERR_TAIL_BYTES = 2000
# `ffmpeg -i` rounds frame rates to two decimals; these are the NTSC rationals behind them.
_NTSC_RATES = {
    f"{n * 1000 / 1001:.2f}": Fraction(n * 1000, 1001) for n in (12, 15, 24, 30, 48, 60, 120)
}


class VideoInfo(BaseModel):
    """Facts about a video file. `width` and `height` are the displayed size."""

    path: str
    width: int
    height: int
    fps: float
    fps_fraction: str
    n_frames: int
    duration_s: float
    codec: str
    pix_fmt: str
    rotation: int  # display rotation in degrees, counter-clockwise, 0..359
    has_audio: bool
    variable_frame_rate: bool | None


def ffmpeg_exe() -> str:
    """The system ffmpeg if it is on PATH, otherwise the binary shipped with imageio-ffmpeg."""
    system = shutil.which("ffmpeg")
    if system:
        return system
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError) as exc:
        raise FileNotFoundError("no ffmpeg on PATH and none from imageio-ffmpeg") from exc


def ffprobe_exe() -> str | None:
    return shutil.which("ffprobe")


def ffmpeg_version() -> str:
    """First line of `ffmpeg -version`."""
    result = subprocess.run(
        [ffmpeg_exe(), "-version"], capture_output=True, text=True, check=True, timeout=30
    )
    return result.stdout.splitlines()[0]


def _input_arg(path: str | Path) -> str:
    # Absolute, so ffmpeg never reads a file name as an option or a protocol.
    return str(Path(path).absolute())


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    if result.returncode != 0:
        tail = result.stderr[-_STDERR_TAIL_BYTES:]
        raise RuntimeError(f"{Path(cmd[0]).name} failed ({result.returncode}): {tail}")
    return result


def _stderr_tail(stderr: IO[bytes]) -> str:
    size = stderr.seek(0, os.SEEK_END)
    stderr.seek(max(0, size - _STDERR_TAIL_BYTES))
    return stderr.read().decode(errors="replace")


def _temp_sibling(dst: Path) -> Path:
    return dst.with_name(f".{dst.stem}.{uuid.uuid4().hex}.tmp.mp4")


def _displayed_size(width: int, height: int, sar: Fraction, rotation: int) -> tuple[int, int]:
    width = round(width * sar)
    return (height, width) if rotation % 180 == 90 else (width, height)


def _rate(text: str | None) -> Fraction | None:
    """A positive rational from "24000/1001" or "1:1"; None for "0/0" and missing values."""
    if not text:
        return None
    try:
        value = Fraction(text.replace(":", "/"))
    except (ValueError, ZeroDivisionError):
        return None
    return value if value > 0 else None


def probe(path: str | Path, *, count_frames: bool = False) -> VideoInfo:
    """Read the facts of a video. With `count_frames` the frame count is exact (decodes all)."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"no video at {path}")
    ffprobe = ffprobe_exe()
    if ffprobe:
        return _probe_ffprobe(ffprobe, path, count_frames)
    return _probe_ffmpeg(path, count_frames)


def _probe_ffprobe(ffprobe: str, path: str | Path, count_frames: bool) -> VideoInfo:
    cmd = [ffprobe, "-v", "error", "-of", "json", "-show_streams", "-show_format"]
    if count_frames:
        cmd.append("-count_frames")
    data = json.loads(_run([*cmd, _input_arg(path)]).stdout)
    streams = data.get("streams", [])
    video = next(
        (
            s
            for s in streams
            if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")
        ),
        None,
    )
    if video is None:
        raise ValueError(f"no video stream in {path}")

    average = _rate(video.get("avg_frame_rate"))
    base = _rate(video.get("r_frame_rate"))
    fps = average or base
    if fps is None:
        raise ValueError(f"no frame rate in {path}")
    rotation = 0
    for side_data in video.get("side_data_list", []):
        if "rotation" in side_data:
            rotation = round(float(side_data["rotation"])) % 360
    width, height = _displayed_size(
        video["width"],
        video["height"],
        _rate(video.get("sample_aspect_ratio")) or Fraction(1),
        rotation,
    )
    duration = float(video.get("duration") or data.get("format", {}).get("duration") or 0.0)
    if count_frames:
        n_frames = int(video["nb_read_frames"])
    else:
        n_frames = int(video.get("nb_frames") or round(duration * fps))
    variable = None
    if average and base:
        variable = abs(float(average / base) - 1.0) > 0.001
    return VideoInfo(
        path=str(path),
        width=width,
        height=height,
        fps=float(fps),
        fps_fraction=f"{fps.numerator}/{fps.denominator}",
        n_frames=n_frames,
        duration_s=duration,
        codec=video.get("codec_name", "unknown"),
        pix_fmt=video.get("pix_fmt", "unknown"),
        rotation=rotation,
        has_audio=any(s.get("codec_type") == "audio" for s in streams),
        variable_frame_rate=variable,
    )


def _probe_ffmpeg(path: str | Path, count_frames: bool) -> VideoInfo:
    """Fallback without ffprobe: parse what `ffmpeg -i` prints."""
    # Exits non-zero because there is no output file; the information is on stderr.
    text = subprocess.run(
        [ffmpeg_exe(), "-hide_banner", "-nostdin", "-i", _input_arg(path)],
        capture_output=True,
        text=True,
        errors="replace",
    ).stderr
    video = re.search(r"^\s*Stream #.*?: Video: (.*)$", text, re.MULTILINE)
    if video is None:
        raise ValueError(f"no video stream in {path}: {text[-_STDERR_TAIL_BYTES:]}")
    line = video.group(1)
    flat = line
    while (stripped := re.sub(r"\([^()]*\)", "", flat)) != flat:
        flat = stripped
    fields = [field.strip() for field in flat.split(",")]
    size = re.search(r", (\d+)x(\d+)", flat)
    rate = re.search(r"([\d.]+) (?:fps|tbr)", flat)
    if size is None or rate is None or len(fields) < 2:
        raise ValueError(f"cannot parse the video stream of {path}: {line}")
    fps = _NTSC_RATES.get(f"{float(rate.group(1)):.2f}") or Fraction(rate.group(1))
    sar = re.search(r"SAR (\d+:\d+)", line)
    turned = re.search(r"rotation of (-?[\d.]+) degrees", text)
    rotation = round(float(turned.group(1))) % 360 if turned else 0
    width, height = _displayed_size(
        int(size.group(1)),
        int(size.group(2)),
        _rate(sar.group(1) if sar else None) or Fraction(1),
        rotation,
    )
    clock = re.search(r"Duration: (\d+):(\d+):([\d.]+)", text)
    duration = 0.0
    if clock:
        hours, minutes, seconds = clock.groups()
        duration = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    return VideoInfo(
        path=str(path),
        width=width,
        height=height,
        fps=float(fps),
        fps_fraction=f"{fps.numerator}/{fps.denominator}",
        n_frames=_count_by_decoding(path) if count_frames else round(duration * fps),
        duration_s=duration,
        codec=fields[0].split()[0],
        pix_fmt=fields[1],
        rotation=rotation,
        has_audio=re.search(r"^\s*Stream #.*?: Audio:", text, re.MULTILINE) is not None,
        variable_frame_rate=None,
    )


def _count_by_decoding(path: str | Path) -> int:
    cmd = [ffmpeg_exe(), "-v", "error", "-nostdin", "-i", _input_arg(path), "-map", "0:v:0"]
    cmd += ["-fps_mode", "passthrough", "-progress", "pipe:1", "-f", "null", "-"]
    counts = re.findall(r"^frame=\s*(\d+)", _run(cmd).stdout, re.MULTILINE)
    return int(counts[-1]) if counts else 0


def _even(value: float) -> int:
    return max(2, int(round(value)) // 2 * 2)


def ingest(
    src: str | Path,
    dst: str | Path,
    *,
    use_range_s: tuple[float, float] | None = None,
    max_long_side_px: int = 1920,
    crf: int = 18,
) -> VideoInfo:
    """Write the normalised copy every later stage reads and return its exact facts.

    Constant frame rate at the source's average rate, upright, square pixels, even size,
    H.264 yuv420p without audio or metadata.
    """
    info = probe(src)
    scale = min(1.0, max_long_side_px / max(info.width, info.height))
    width, height = _even(info.width * scale), _even(info.height * scale)

    cmd = [ffmpeg_exe(), "-v", "error", "-nostdin", "-y"]
    if use_range_s is not None:
        start, end = use_range_s
        if not 0 <= start < end:
            raise ValueError(f"use_range_s must satisfy 0 <= start < end, got {use_range_s}")
        cmd += ["-ss", f"{start:.6f}", "-t", f"{end - start:.6f}"]
    filters = (
        f"setpts=PTS-STARTPTS,fps={info.fps_fraction},"
        f"scale={width}:{height}:out_range=tv,setsar=1,format=yuv420p"
    )
    cmd += ["-i", _input_arg(src), "-map", "0:v:0", "-an", "-sn", "-dn"]
    cmd += ["-map_metadata", "-1", "-map_chapters", "-1", "-vf", filters]
    cmd += ["-c:v", "libx264", "-crf", str(crf), "-movflags", "+faststart"]

    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = _temp_sibling(dst)
    try:
        _run([*cmd, _input_arg(tmp)])
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)
    return probe(dst, count_frames=True)


def iter_frames(
    path: str | Path, *, start_frame: int = 0, max_frames: int | None = None
) -> Iterator[np.ndarray]:
    """Every decoded frame exactly once, in order, from `start_frame` on."""
    if start_frame < 0 or (max_frames is not None and max_frames < 0):
        raise ValueError("start_frame and max_frames must not be negative")
    if max_frames == 0:
        return
    info = probe(path)
    frame_bytes = info.width * info.height * 3
    cmd = [ffmpeg_exe(), "-v", "error", "-nostdin", "-i", _input_arg(path), "-map", "0:v:0"]
    # The scale fixes the output to the probed size (it only resamples non-square pixels).
    cmd += ["-vf", f"scale={info.width}:{info.height}", "-fps_mode", "passthrough"]
    if max_frames is not None:
        cmd += ["-frames:v", str(start_frame + max_frames)]
    cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]

    with tempfile.TemporaryFile() as stderr:
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=stderr)
        assert process.stdout is not None
        try:
            index = 0
            while True:
                buffer = bytearray(process.stdout.read(frame_bytes))
                if len(buffer) < frame_bytes:
                    break
                if index >= start_frame:
                    yield np.frombuffer(buffer, np.uint8).reshape(info.height, info.width, 3)
                index += 1
            if process.wait() != 0 or buffer:
                raise RuntimeError(f"ffmpeg failed reading {path}: {_stderr_tail(stderr)}")
        finally:
            if process.poll() is None:
                process.kill()
            process.stdout.close()
            process.wait()


def read_frames(path: str | Path, frame_idxs: Sequence[int]) -> list[np.ndarray]:
    """The frames at `frame_idxs`, in the order asked for. Decodes once from the start."""
    if not frame_idxs:
        return []
    if min(frame_idxs) < 0:
        raise IndexError(f"negative frame index in {list(frame_idxs)}")
    wanted = set(frame_idxs)
    found = {
        index: frame
        for index, frame in enumerate(iter_frames(path, max_frames=max(wanted) + 1))
        if index in wanted
    }
    if missing := sorted(wanted - found.keys()):
        raise IndexError(f"{path} has no frame {missing}")
    return [found[index] for index in frame_idxs]


def read_frame(path: str | Path, frame_idx: int) -> np.ndarray:
    return read_frames(path, [frame_idx])[0]


class VideoWriter:
    """Encode RGB frames to a constant-frame-rate H.264 file.

    The file appears at `path` only after a clean close.
    """

    def __init__(
        self, path: str | Path, width: int, height: int, fps: float | str, *, crf: int = 18
    ) -> None:
        if width <= 0 or height <= 0 or width % 2 or height % 2:
            raise ValueError(f"yuv420p needs a positive even size, got {width}x{height}")
        rate = Fraction(fps) if isinstance(fps, str) else Fraction(fps).limit_denominator(1001)
        if rate <= 0:
            raise ValueError(f"fps must be positive, got {fps}")
        self.path = Path(path)
        self.width = width
        self.height = height
        self._n_frames = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._tmp = _temp_sibling(self.path)
        # Convert with BT.709 and say so, else players guess and shift the colours.
        cmd = [ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24"]
        cmd += ["-video_size", f"{width}x{height}", "-framerate", str(rate), "-i", "pipe:0", "-an"]
        filters = "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"
        cmd += ["-vf", f"{filters},setparams=color_primaries=bt709:color_trc=bt709"]
        cmd += ["-c:v", "libx264", "-crf", str(crf), "-movflags", "+faststart"]
        cmd.append(_input_arg(self._tmp))
        self._stderr = tempfile.TemporaryFile()  # a file cannot fill up and block ffmpeg
        try:
            self._process: subprocess.Popen[bytes] | None = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stderr=self._stderr
            )
        except OSError:
            self._stderr.close()
            raise

    def write(self, frame_rgb: np.ndarray) -> None:
        if self._process is None or self._process.stdin is None:
            raise RuntimeError("VideoWriter is closed")
        expected = (self.height, self.width, 3)
        if frame_rgb.shape != expected or frame_rgb.dtype != np.uint8:
            raise ValueError(
                f"expected a uint8 frame of shape {expected}, "
                f"got {frame_rgb.dtype} {frame_rgb.shape}"
            )
        try:
            self._process.stdin.write(frame_rgb.tobytes())
        except BrokenPipeError:
            self._finish(keep=True)  # raises with ffmpeg's own message
        self._n_frames += 1

    def close(self) -> None:
        if self._process is None:
            return
        if self._n_frames == 0:
            self._finish(keep=False)
            raise RuntimeError(f"no frames written to {self.path}")
        self._finish(keep=True)

    def _finish(self, *, keep: bool) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        try:
            if not keep:
                process.kill()
            try:
                if process.stdin is not None:
                    process.stdin.close()
            except BrokenPipeError:
                log.debug("ffmpeg had already closed the pipe")
            returncode = process.wait()
            if keep:
                if returncode != 0:
                    tail = _stderr_tail(self._stderr)
                    raise RuntimeError(f"ffmpeg failed writing {self.path}: {tail}")
                os.replace(self._tmp, self.path)
        finally:
            self._stderr.close()
            self._tmp.unlink(missing_ok=True)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if exc_type is None:
            self.close()
        else:
            self._finish(keep=False)


def resize_long_side(frame: np.ndarray, long_side_px: int) -> np.ndarray:
    """Shrink so the long side is `long_side_px`. Never upscales."""
    height, width = frame.shape[:2]
    scale = long_side_px / max(height, width)
    if scale >= 1:
        return frame
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
