from collections.abc import Callable
from importlib import metadata
from pathlib import Path

import pytest

from doorwatch import doctor
from doorwatch.config import Config, apply_overrides, load_config


@pytest.fixture
def cfg() -> Config:
    return load_config(overrides={"reasoner.model": "auto", "reasoner.backend": "ollama"})


def _models(monkeypatch: pytest.MonkeyPatch, result: Callable[[], dict[str, bool]]) -> None:
    monkeypatch.setattr(doctor, "_installed_ollama_models", result)


def _down() -> dict[str, bool]:
    raise ConnectionError("refused")


def test_ollama_down_depends_on_pin(monkeypatch: pytest.MonkeyPatch, cfg: Config) -> None:
    _models(monkeypatch, _down)
    pinned = apply_overrides(cfg, {"reasoner.model": "gemma4:e4b"})
    assert doctor.check_ollama(cfg).status == "warn"
    assert doctor.check_ollama(pinned).status == "error"
    rules = apply_overrides(pinned, {"reasoner.backend": "rules"})
    assert doctor.check_ollama(rules).status == "warn"


def test_ollama_pinned_model(monkeypatch: pytest.MonkeyPatch, cfg: Config) -> None:
    _models(monkeypatch, lambda: {"gemma4:e4b": True, "text:latest": False})

    def status(model: str) -> str:
        return doctor.check_ollama(apply_overrides(cfg, {"reasoner.model": model})).status

    assert status("gemma4:e4b") == "ok"
    assert status("text") == "error"  # installed, no vision
    assert status("absent:1b") == "error"
    assert "gemma4:e4b" in doctor.check_ollama(cfg).detail


def test_missing_font_is_error(
    monkeypatch: pytest.MonkeyPatch, cfg: Config, tmp_path: Path
) -> None:
    monkeypatch.setattr(doctor.paths, "fonts_dir", lambda: tmp_path)
    check = doctor.check_fonts(cfg)
    assert check.status == "error"
    assert "Inter-Regular.ttf" in check.detail


def test_two_opencv_distributions_is_error(monkeypatch: pytest.MonkeyPatch, cfg: Config) -> None:
    installed = {"opencv-python", "opencv-python-headless"}

    def version(name: str) -> str:
        if name in installed:
            return "1.0"
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(doctor.metadata, "version", version)
    assert doctor.check_opencv(cfg).status == "error"
    installed.remove("opencv-python-headless")
    assert doctor.check_opencv(cfg).status == "ok"


@pytest.mark.parametrize(
    ("cuda", "mps", "requested", "expected"),
    [
        (True, True, "auto", "cuda"),
        (False, True, "auto", "mps"),
        (False, False, "auto", "cpu"),
        (False, True, "cuda", "mps"),
        (False, False, "mps", "cpu"),
        (True, True, "cpu", "cpu"),
    ],
)
def test_pick_device(
    monkeypatch: pytest.MonkeyPatch, cuda: bool, mps: bool, requested: str, expected: str
) -> None:
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    assert doctor.pick_device(requested) == expected


def test_one_failing_check_does_not_hide_others(
    monkeypatch: pytest.MonkeyPatch, cfg: Config
) -> None:
    def missing() -> str:
        raise FileNotFoundError("no ffmpeg")

    _models(monkeypatch, _down)
    monkeypatch.setattr(doctor.video, "ffmpeg_exe", missing)
    checks = {check.name: check for check in doctor.run_checks(cfg)}
    assert checks["ffmpeg"].status == "error"
    assert checks["Config"].status == "ok"
