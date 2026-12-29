from pathlib import Path

import pytest
import typer
import yaml
from typer.testing import CliRunner

from doorwatch import cli, doctor, paths
from doorwatch.io import fetch, video
from doorwatch.io.manifest import Manifest

runner = CliRunner(env={"COLUMNS": "250"})


def _manifest(directory: Path) -> Manifest:
    entry = {
        "source": {
            "page": None,
            "download": None,
            "licence": "test",
            "licence_checked": None,
            "publish_ok": False,
            "sha256": None,
        },
        "staged": True,
        "camera": "static",
        "baked_overlay": False,
        "use_range_s": None,
        "zones": {"entry": None, "lock": None},
        "expected": {"max_state": "NORMAL", "evident_at_s": None, "labelled_by": "test"},
    }
    clips = [
        {**entry, "id": i, "file": str(directory / f"{i}.mp4"), "split": split}
        for i, split in (("a", "dev"), ("b", "holdout"))
    ]
    return Manifest.model_validate({"clips": clips})


@pytest.fixture
def manifest_file(tmp_path: Path) -> Path:
    path = tmp_path / "clips.yaml"
    path.write_text(yaml.safe_dump(_manifest(tmp_path).model_dump(mode="json")))
    return path


def test_help_lists_doctor() -> None:
    result = runner.invoke(cli.app, ["--help"])
    assert result.exit_code == 0
    assert "doctor" in result.output


@pytest.mark.parametrize(("status", "code"), [("ok", 0), ("warn", 0), ("error", 1)])
def test_doctor_exit_code(monkeypatch: pytest.MonkeyPatch, status: str, code: int) -> None:
    check = doctor.Check(name="x", status=status, detail="[not markup]")
    monkeypatch.setattr(doctor, "run_checks", lambda cfg: [check])
    result = runner.invoke(cli.app, ["doctor"])
    assert result.exit_code == code
    assert "[not markup]" in result.output


def test_parse_sets() -> None:
    sets = ["a.b=true", "c=0.5", "d=null", "e=x=y"]
    assert cli._parse_sets(sets) == {"a.b": True, "c": 0.5, "d": None, "e": "x=y"}
    with pytest.raises(typer.BadParameter):
        cli._parse_sets(["novalue"])


def test_load_cfg_applies_sets() -> None:
    assert cli._load_cfg(None, ["render.lang=en"]).render.lang == "en"
    with pytest.raises(typer.BadParameter):
        cli._load_cfg(None, ["no.such=1"])


def test_select(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)

    def ids(clips: list[str] | None, split: cli.Split) -> list[str]:
        return [s.id for s in cli._select(manifest, clips, split)]

    assert ids(None, cli.Split.ALL) == ["a", "b"]
    assert ids([], cli.Split.DEV) == ["a"]
    assert ids(None, cli.Split.HOLDOUT) == ["b"]
    assert ids(["b"], cli.Split.DEV) == ["b"]
    with pytest.raises(typer.BadParameter):
        ids(["nope"], cli.Split.ALL)


def test_guard_holdout(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    manifest = _manifest(tmp_path)
    sources = cli._select(manifest, None, cli.Split.ALL)
    assert cli._guard_holdout(manifest, sources, True) == sources
    assert capsys.readouterr().out == ""
    assert [s.id for s in cli._guard_holdout(manifest, sources, False)] == ["a"]
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 1 and out[0].endswith(": b")


@pytest.mark.parametrize(
    ("status", "code"), [("downloaded", 0), ("refused", 0), ("sha_mismatch", 1)]
)
def test_fetch(
    monkeypatch: pytest.MonkeyPatch, manifest_file: Path, status: str, code: int
) -> None:
    def fake(sources):
        return [
            fetch.FetchResult(
                clip_id=s.id,
                status=status,
                sha256=None if status == "refused" else "f" * 64,
                path=s.file,
                detail="[why]",
            )
            for s in sources
        ]

    monkeypatch.setattr(fetch, "fetch_all", fake)
    result = runner.invoke(cli.app, ["fetch", "--manifest", str(manifest_file)])
    assert result.exit_code == code, result.output
    assert (f"b  sha256: {'f' * 64}" in result.output) == (status == "downloaded")
    assert ("MISSING FILES" in result.output) == (status == "refused")
    if status == "refused":
        assert "[why]" in result.output


def test_ingest_and_probe(manifest_file: Path, make_frames) -> None:
    """`a` has a raw file and `b` does not: `a` is processed, `b` reported, exit code 1."""
    with video.VideoWriter(manifest_file.parent / "a.mp4", 320, 180, 10) as writer:
        for frame in make_frames(20):
            writer.write(frame)
    args = ["--manifest", str(manifest_file)]

    first = runner.invoke(cli.app, ["ingest", *args])
    assert first.exit_code == 1, first.output
    assert "new" in first.output and "doorwatch fetch" in first.output
    second = runner.invoke(cli.app, ["ingest", "-c", "a", *args])
    assert second.exit_code == 0, second.output
    assert "cached" in second.output

    probed = runner.invoke(cli.app, ["probe", *args])
    assert probed.exit_code == 1, probed.output
    assert "under 8 s" in probed.output and "under 720p" in probed.output
    assert (paths.vetting_dir("a") / "sheet.jpg").is_file()
    assert (paths.vetting_dir("a") / "grid.jpg").is_file()


def test_perceive(monkeypatch: pytest.MonkeyPatch, manifest_file: Path) -> None:
    """The stage is replaced: a clip that is not ingested is reported and gives exit code 1."""
    from doorwatch.perception import stage

    def fake(clip, cfg, *, force=False):
        if clip.id == "b":
            raise FileNotFoundError("run `doorwatch ingest` first")
        return stage.PerceptionSummary(
            clip_id=clip.id,
            n_frames=40,
            fps=10,
            backend="rfdetr_keypoint",
            model_id="fake",
            device="cpu",
            infer_fps=12.5,
            stage_fps=10,
            n_tracks=2,
            frames_with_person=30,
            frames_with_skeleton=29,
            skeleton_frame_share=29 / 40,
            jitter_raw_px=1.5,
            jitter_smooth_px=None,
            detection_cached=True,
            tracking_cached=True,
        )

    monkeypatch.setattr(stage, "run_perception", fake)
    args = ["perceive", "--manifest", str(manifest_file)]
    ok = runner.invoke(cli.app, args)  # default split is dev
    assert ok.exit_code == 0, ok.output
    assert "29/40" in ok.output and "1.50 / -" in ok.output and "cached" in ok.output
    failed = runner.invoke(cli.app, [*args, "--split", "all"])
    assert failed.exit_code == 1, failed.output
    assert "missing" in failed.output and "doorwatch ingest" in failed.output
