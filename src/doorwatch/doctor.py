"""Environment checks behind `doorwatch doctor` (spec section 4)."""

import logging
import shutil
import sys
from collections.abc import Callable
from importlib import metadata
from typing import Literal

from pydantic import BaseModel

from doorwatch import paths
from doorwatch.config import Config, config_hash
from doorwatch.io import video

log = logging.getLogger(__name__)

Status = Literal["ok", "warn", "error"]

FONT_FILES = [
    "Inter-Regular.ttf",
    "Inter-Medium.ttf",
    "Inter-SemiBold.ttf",
    "Inter-Bold.ttf",
    "JetBrainsMono-Regular.ttf",
    "JetBrainsMono-Medium.ttf",
    "JetBrainsMono-Bold.ttf",
]
OPENCV_DISTRIBUTIONS = ["opencv-python", "opencv-python-headless", "opencv-contrib-python"]
MIN_FREE_GB = 5.0
OLLAMA_TIMEOUT_S = 10.0


class Check(BaseModel):
    name: str
    status: Status
    detail: str


def check_python(cfg: Config) -> Check:
    version = ".".join(str(part) for part in sys.version_info[:3])
    ok = tuple(sys.version_info[:2]) == (3, 12)
    detail = version if ok else f"{version}, need 3.12.x"
    return Check(name="Python", status="ok" if ok else "error", detail=detail)


def pick_device(requested: str) -> str:
    """The torch device to use: `requested` if available, else the first of cuda, mps, cpu."""
    import torch

    available = {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
    }
    if available.get(requested, False):
        return requested
    return next(name for name, present in available.items() if present)


def check_torch(cfg: Config) -> Check:
    import torch

    requested = cfg.perception.device
    device = pick_device(requested)
    if requested in ("auto", device):
        return Check(name="torch", status="ok", detail=f"{torch.__version__}, device {device}")
    detail = f"{torch.__version__}, {requested} is not available, falling back to {device}"
    return Check(name="torch", status="warn", detail=detail)


def check_ffmpeg(cfg: Config) -> Check:
    path = video.ffmpeg_exe()
    return Check(name="ffmpeg", status="ok", detail=f"{path}: {video.ffmpeg_version()}")


def check_ffprobe(cfg: Config) -> Check:
    path = video.ffprobe_exe()
    if path:
        return Check(name="ffprobe", status="ok", detail=path)
    return Check(name="ffprobe", status="warn", detail="no system ffprobe on PATH")


def check_opencv(cfg: Config) -> Check:
    found = []
    for name in OPENCV_DISTRIBUTIONS:
        try:
            found.append(f"{name} {metadata.version(name)}")
        except metadata.PackageNotFoundError:
            continue
    if len(found) == 1:
        return Check(name="OpenCV", status="ok", detail=found[0])
    detail = f"need exactly one distribution, found: {', '.join(found) or 'none'}"
    return Check(name="OpenCV", status="error", detail=detail)


def check_fonts(cfg: Config) -> Check:
    from PIL import ImageFont

    bad = []
    for name in FONT_FILES:
        try:
            ImageFont.truetype(str(paths.fonts_dir() / name), 12)
        except OSError:
            bad.append(name)
    if bad:
        detail = f"missing or unloadable: {', '.join(bad)}"
        return Check(name="Fonts", status="error", detail=detail)
    return Check(name="Fonts", status="ok", detail=f"{len(FONT_FILES)} fonts load")


def _installed_ollama_models() -> dict[str, bool]:
    """Installed model name -> whether it reports the `vision` capability."""
    import ollama

    client = ollama.Client(timeout=OLLAMA_TIMEOUT_S)
    models: dict[str, bool] = {}
    for entry in client.list().models:
        if not entry.model:
            continue
        try:
            capabilities = client.show(entry.model).capabilities or []
        except Exception:  # one broken model must not hide the others
            log.debug("ollama show failed for %s", entry.model, exc_info=True)
            capabilities = []
        models[entry.model] = "vision" in capabilities
    return models


def check_ollama(cfg: Config) -> Check:
    reasoner = cfg.reasoner
    pinned = reasoner.model != "auto" and reasoner.backend == "ollama"
    failure: Status = "error" if pinned else "warn"
    try:
        models = _installed_ollama_models()
    except Exception as exc:
        return Check(name="Ollama", status=failure, detail=f"server not answering: {exc}")

    vision = [name for name, has_vision in models.items() if has_vision]
    listing = f"vision models: {', '.join(vision) or 'none'}"
    if reasoner.model == "auto":
        usable = [name for name in reasoner.candidates if name in vision]
        detail = f"usable candidates: {', '.join(usable) or 'none'}; {listing}"
        return Check(name="Ollama", status="ok" if usable else "warn", detail=detail)
    if reasoner.backend != "ollama":
        detail = f"not used by backend {reasoner.backend}; {listing}"
        return Check(name="Ollama", status="ok", detail=detail)

    # Ollama lists an untagged model as name:latest.
    pin = reasoner.model if ":" in reasoner.model else f"{reasoner.model}:latest"
    if pin not in models:
        detail = f"pinned model {reasoner.model} is not installed; {listing}"
        return Check(name="Ollama", status=failure, detail=detail)
    if not models[pin]:
        detail = f"pinned model {reasoner.model} has no vision capability; {listing}"
        return Check(name="Ollama", status=failure, detail=detail)
    return Check(name="Ollama", status="ok", detail=f"pinned {reasoner.model}; {listing}")


def check_disk(cfg: Config) -> Check:
    free_gb = shutil.disk_usage(paths.repo_root()).free / 1e9
    status: Status = "warn" if free_gb < MIN_FREE_GB else "ok"
    return Check(name="Disk", status=status, detail=f"{free_gb:.1f} GB free")


def check_config(cfg: Config) -> Check:
    return Check(name="Config", status="ok", detail=f"loaded, hash {config_hash(cfg, 'all')[:12]}")


def _guarded(name: str, check: Callable[[Config], Check], cfg: Config) -> Check:
    try:
        return check(cfg)
    except Exception as exc:
        log.debug("check %s failed", name, exc_info=True)
        return Check(name=name, status="error", detail=f"{type(exc).__name__}: {exc}")


def run_checks(cfg: Config) -> list[Check]:
    checks: list[tuple[str, Callable[[Config], Check]]] = [
        ("Python", check_python),
        ("torch", check_torch),
        ("ffmpeg", check_ffmpeg),
        ("ffprobe", check_ffprobe),
        ("OpenCV", check_opencv),
        ("Fonts", check_fonts),
        ("Ollama", check_ollama),
        ("Disk", check_disk),
        ("Config", check_config),
    ]
    return [_guarded(name, check, cfg) for name, check in checks]
