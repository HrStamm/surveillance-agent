"""Finding ffmpeg and ffprobe."""

import shutil
import subprocess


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
