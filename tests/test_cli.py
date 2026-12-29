from pathlib import Path

import pytest
import typer
import yaml
from typer.testing import CliRunner

from doorwatch import cli, doctor, paths
from doorwatch.config import load_config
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


class _NoModel:
    backend, model, is_local = "rules", "rules-v1", True

    def warm_up(self) -> None:
        pass


@pytest.fixture
def fake_stages(monkeypatch: pytest.MonkeyPatch) -> dict[str, list]:
    """`reason` and `fuse` with the runners replaced; records what reaches them."""
    from doorwatch.cues.stage import StaleUpstreamError
    from doorwatch.fusion import stage as fusion_stage
    from doorwatch.reasoning import base
    from doorwatch.reasoning import stage as reasoning_stage

    seen: dict[str, list] = {"reason": [], "fuse": [], "log": []}

    def reasoning(clip, cfg, *, variant=None, force=False, reasoner=None):
        seen["reason"].append((clip.id, variant, cfg.reasoner))
        if variant == "stale":
            raise StaleUpstreamError(f"{clip.id}: run `doorwatch cues` first")
        return reasoning_stage.ReasoningSummary(
            clip_id=clip.id,
            variant=variant,
            backend="rules",
            model="rules-v1",
            schedule="live_sim",
            n_ticks=3,
            n_model_calls=2,
            n_dropped=1,
            n_no_person=0,
            n_invalid=0,
            n_retried=0,
            latency_median_s=1.25,
            latency_p90_s=1.5,
            latency_max_s=1.5,
            activities={"waiting": 2},
            prompt_sha="x",
        )

    def fusion(clip, cfg, *, variant=None, force=False):
        seen["fuse"].append((clip.id, variant, cfg.reasoner))
        if variant == "stale":
            raise StaleUpstreamError(f"{clip.id}: run `doorwatch reason` first")
        return fusion_stage.FusionSummary(
            clip_id=clip.id,
            variant=variant,
            max_state="NORMAL",
            t_first_suspicious=None,
            t_alert=None,
            t_first_person=0.0,
            state_frames={"NORMAL": 1},
        )

    monkeypatch.setattr(base, "make_reasoner", lambda cfg: _NoModel())
    monkeypatch.setattr(reasoning_stage, "run_reasoning", reasoning)
    monkeypatch.setattr(
        reasoning_stage, "write_decision_table", lambda *a: paths.eval_dir() / "table.md"
    )
    monkeypatch.setattr(
        reasoning_stage, "record_holdout_run", lambda ids, cfg, **kw: seen["log"].append(ids)
    )
    monkeypatch.setattr(fusion_stage, "run_fusion", fusion)
    return seen


@pytest.mark.parametrize("command", ["reason", "fuse"])
def test_holdout_guard(manifest_file: Path, fake_stages, command: str) -> None:
    args = [command, "--manifest", str(manifest_file), "--split", "all"]
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    assert "skipping holdout clips" in result.output
    assert [c[0] for c in fake_stages[command]] == ["a"]
    assert fake_stages["log"] == []

    fake_stages[command].clear()
    result = runner.invoke(cli.app, [*args, "--holdout-run"])
    assert result.exit_code == 0, result.output
    assert [c[0] for c in fake_stages[command]] == ["a", "b"]
    assert fake_stages["log"] == ([["a", "b"]] if command == "reason" else [])

    # A holdout run that selects no holdout clip leaves no marker.
    fake_stages["log"].clear()
    runner.invoke(cli.app, [command, "--manifest", str(manifest_file), "--holdout-run"])
    assert fake_stages["log"] == []


@pytest.mark.parametrize("command", ["reason", "fuse"])
def test_variant(manifest_file: Path, fake_stages, command: str) -> None:
    def run(*extra: str):
        fake_stages[command].clear()
        result = runner.invoke(cli.app, [command, "--manifest", str(manifest_file), *extra])
        assert result.exit_code == 0, result.output
        [(_, variant, reasoner)] = fake_stages[command]
        return variant, reasoner

    variant, reasoner = run()
    assert variant is None and reasoner.backend == "ollama"
    variant, reasoner = run("--variant", "A")
    assert variant == "A" and reasoner.backend == "rules"
    variant, reasoner = run("--variant", "B", "--set", "reasoner.pass_cue_hints=true")
    assert variant == "B" and reasoner.pass_cue_hints  # --set wins over the row
    variant, reasoner = run("--variant", "C")  # the default row
    assert variant is None and reasoner.pass_cue_hints
    variant, reasoner = run("--variant", "other", "--set", "reasoner.model=m")
    assert variant == "other" and reasoner.model == "m" and reasoner.backend == "ollama"

    failed = runner.invoke(
        cli.app, [command, "--manifest", str(manifest_file), "--variant", "stale"]
    )
    assert failed.exit_code == 1 and "run `doorwatch" in failed.output


def test_reasoner_error(monkeypatch: pytest.MonkeyPatch, manifest_file: Path, fake_stages) -> None:
    from doorwatch.reasoning import base

    class Down(_NoModel):
        def warm_up(self) -> None:
            raise base.ReasonerError("Ollama is not answering")

    ok = runner.invoke(cli.app, ["reason", "--smoke-test"])
    assert ok.exit_code == 0 and "rules-v1" in ok.output
    monkeypatch.setattr(base, "make_reasoner", lambda cfg: Down())
    for extra in (["--smoke-test"], ["--manifest", str(manifest_file)]):
        result = runner.invoke(cli.app, ["reason", *extra])
        assert result.exit_code == 1 and "Ollama is not answering" in result.output
    assert fake_stages["reason"] == []


def test_cues_command(manifest_file: Path) -> None:
    result = runner.invoke(cli.app, ["cues", "--manifest", str(manifest_file)])
    assert result.exit_code == 1, result.output
    assert "skipped" in result.output and "doorwatch ingest" in result.output


@pytest.mark.parametrize(("ok", "code"), [(True, 0), (False, 1)])
def test_render(monkeypatch: pytest.MonkeyPatch, manifest_file: Path, ok: bool, code: int) -> None:
    from doorwatch.render import stage

    seen: list[tuple[str, str | None, bool]] = []

    def fake_render(clip, cfg, *, variant=None, tag=None, force=False):
        seen.append((clip.id, variant, force))
        return stage.RenderSummary(
            clip_id=clip.id,
            variant=variant,
            n_frames=90,
            seconds=3.0,
            fps=30,
            path=paths.render_path(clip.id, variant),
        )

    def fake_check(path):
        return stage.VideoCheck(
            path=path,
            width=1080,
            height=1350,
            codec="h264",
            pix_fmt="yuv420p",
            fps=30,
            has_audio=False,
            ok=ok,
        )

    def fake_review(clip, cfg, *, variant=None):
        sheet = paths.review_dir(clip.id, variant) / "sheet.jpg"
        return stage.ReviewFrames(frames=[], sheet=sheet, small=sheet)

    monkeypatch.setattr(stage, "run_render", fake_render)
    monkeypatch.setattr(stage, "verify_video", fake_check)
    monkeypatch.setattr(stage, "write_review_frames", fake_review)
    args = ["render", "--manifest", str(manifest_file), "--variant", "x", "--force"]
    result = runner.invoke(cli.app, args)  # default split is dev
    assert result.exit_code == code, result.output
    assert "1080x1350 h264 yuv420p 30fps" in result.output.replace("\n", " ")
    assert ("FAIL" in result.output) is not ok
    assert "sheet.jpg" not in result.output
    assert seen == [("a", "x", True)]

    # holdout clips are not guarded: drawing cached states is always allowed
    reviewed = runner.invoke(cli.app, [*args, "--split", "all", "--review"])
    assert reviewed.exit_code == code, reviewed.output
    assert "review sheet" in reviewed.output and [c for c, *_ in seen[1:]] == ["a", "b"]


def test_render_skips_a_clip_without_states(manifest_file: Path) -> None:
    result = runner.invoke(cli.app, ["render", "--manifest", str(manifest_file)])
    assert result.exit_code == 1, result.output
    assert "skipped" in result.output and "doorwatch fuse" in result.output


def test_eval_runs_no_stage_without_ablation(
    monkeypatch: pytest.MonkeyPatch, manifest_file: Path
) -> None:
    from doorwatch.eval import metrics

    def fail(*args, **kwargs):
        raise AssertionError("eval without --ablation must not run a stage")

    monkeypatch.setattr(metrics, "run_ablation", fail)
    result = runner.invoke(cli.app, ["eval", "--manifest", str(manifest_file)])
    assert result.exit_code == 1, result.output  # nothing cached: nothing to evaluate
    assert "not run" in result.output and "nothing could be evaluated" in result.output
    assert paths.eval_json_path().is_file() and paths.results_md_path().is_file()


def test_eval_holdout_run_needs_ablation(manifest_file: Path) -> None:
    result = runner.invoke(cli.app, ["eval", "--holdout-run", "--manifest", str(manifest_file)])
    assert result.exit_code == 2
    assert "reason --holdout-run" in result.output


@pytest.mark.parametrize("flag", [[], ["--holdout-run"]])
def test_eval_ablation_passes_the_flag(
    monkeypatch: pytest.MonkeyPatch, manifest_file: Path, flag: list[str]
) -> None:
    from doorwatch.eval import metrics

    data = load_config().model_dump(mode="json")
    data["ablation"] = [{"id": "C", "label": "Default", "set": {}}]
    config = manifest_file.parent / "config.yaml"
    config.write_text(yaml.safe_dump(data))

    seen: list[bool] = []

    def fake(manifest, cfg, *, holdout_run, command=""):
        seen.append(holdout_run)
        return ["a note"]

    monkeypatch.setattr(metrics, "run_ablation", fake)
    files = ["--manifest", str(manifest_file), "--config", str(config)]
    args = ["eval", "--ablation", *files, *flag]
    result = runner.invoke(cli.app, args)
    assert seen == [bool(flag)]
    assert "a note" in result.output


@pytest.fixture
def storyboard_file(tmp_path: Path) -> Path:
    """No clip ids, so `all` skips the final step; independent of the real storyboard."""
    path = tmp_path / "storyboard.yaml"
    storyboard = {
        "output": str(tmp_path / "final.mp4"),
        "poster": str(tmp_path / "poster.png"),
        "fps": 30,
        "intro_text": None,
        "transition_frames": 6,
        "poster_after_alert_s": 0.5,
        "segments": [{"clip_id": None, "end_s": 9.0, "tag": "KLIP 1"}],
        "end_card": {"duration_s": 2.5, "lines": []},
    }
    path.write_text(yaml.safe_dump(storyboard))
    return path


@pytest.mark.parametrize(("ok", "code"), [(True, 0), (False, 1)])
def test_final(
    monkeypatch: pytest.MonkeyPatch,
    manifest_file: Path,
    storyboard_file: Path,
    ok: bool,
    code: int,
) -> None:
    from doorwatch.render import final_cut, stage

    seen: list = []

    def fake(cfg, fc, sources, *, stills_dir=None):
        seen.append((sorted(sources), stills_dir))
        check = stage.VideoCheck(
            path=paths.final_video_path(),
            width=1080,
            height=1350,
            codec="h264",
            pix_fmt="yuv420p",
            fps=30,
            has_audio=False,
            ok=ok,
        )
        return final_cut.FinalSummary(
            segments=[],
            end_card_lines=["2 klip [x]"],
            clips=2,
            alerts=1,
            false_alarms=0,
            matches_eval=True,
            duration_s=14.0,
            n_frames=420,
            video=check,
            first_frame_persons=0,
            first_frame_provisional=1,
            output=paths.final_video_path(),
            poster=paths.poster_path(),
            stills=[],
            warnings=["careful"],
        )

    monkeypatch.setattr(final_cut, "build_final", fake)
    args = ["final", "--manifest", str(manifest_file), "--final-cut", str(storyboard_file)]
    result = runner.invoke(cli.app, args)
    assert result.exit_code == code, result.output
    assert "2 klip [x]" in result.output and "warning: careful" in result.output
    runner.invoke(cli.app, [*args, "--stills"])
    assert seen == [(["a", "b"], None), (["a", "b"], paths.stills_dir())]


def test_final_refused(
    monkeypatch: pytest.MonkeyPatch, manifest_file: Path, storyboard_file: Path
) -> None:
    from doorwatch.render import final_cut

    def fake(*args, **kwargs):
        raise final_cut.FinalCutError("segment 1 has no clip_id")

    monkeypatch.setattr(final_cut, "build_final", fake)
    args = ["final", "--manifest", str(manifest_file), "--final-cut", str(storyboard_file)]
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 1 and "segment 1 has no clip_id" in result.output


@pytest.fixture
def every_stage(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """All runners behind `all` replaced; returns the (stage, clip) calls in order."""
    from types import SimpleNamespace

    from doorwatch.cues import stage as cues_stage
    from doorwatch.eval import metrics, report
    from doorwatch.fusion import stage as fusion_stage
    from doorwatch.io import ingest
    from doorwatch.perception import stage as perception_stage
    from doorwatch.reasoning import base
    from doorwatch.reasoning import stage as reasoning_stage
    from doorwatch.render import stage
    from doorwatch.schemas import State

    calls: list[tuple[str, str]] = []

    def runner_for(name: str, **result):
        def run(clip, cfg, **kwargs):
            calls.append((name, clip.id))
            return SimpleNamespace(**result)

        return run

    def fetch_all(sources):
        calls.append(("fetch", sources[0].id))
        return [fetch.FetchResult(clip_id=sources[0].id, status="exists", path="x")]

    class Model:
        def warm_up(self) -> None:
            calls.append(("warm_up", "-"))

    monkeypatch.setattr(fetch, "fetch_all", fetch_all)
    monkeypatch.setattr(ingest, "is_cached", lambda clip, cfg: False)
    monkeypatch.setattr(ingest, "run_ingest", runner_for("ingest"))
    monkeypatch.setattr(
        perception_stage, "run_perception", runner_for("perceive", n_frames=1, n_tracks=1)
    )
    monkeypatch.setattr(cues_stage, "run_cues", runner_for("cues", cached=False))
    monkeypatch.setattr(base, "make_reasoner", lambda cfg: Model())
    monkeypatch.setattr(
        reasoning_stage, "run_reasoning", runner_for("reason", cached=False, n_model_calls=1)
    )
    monkeypatch.setattr(reasoning_stage, "write_decision_table", lambda *a: None)
    monkeypatch.setattr(
        reasoning_stage,
        "record_holdout_run",
        lambda ids, cfg, **kw: calls.append(("holdout_log", ",".join(ids))),
    )
    monkeypatch.setattr(
        fusion_stage, "run_fusion", runner_for("fuse", cached=False, max_state=State.NORMAL)
    )
    monkeypatch.setattr(stage, "run_render", runner_for("render", cached=False, path=Path("v")))
    monkeypatch.setattr(stage, "verify_video", lambda path: SimpleNamespace(ok=True))
    monkeypatch.setattr(metrics, "evaluate", lambda manifest, cfg: calls.append(("eval", "-")))
    monkeypatch.setattr(report, "write_all", lambda *a: [paths.eval_json_path()])
    return calls


_STAGES = ["fetch", "ingest", "perceive", "cues", "reason", "fuse", "render"]


def _all_args(manifest_file: Path, storyboard_file: Path) -> list[str]:
    return ["all", "--manifest", str(manifest_file), "--final-cut", str(storyboard_file)]


def test_all(every_stage: list, manifest_file: Path, storyboard_file: Path) -> None:
    result = runner.invoke(cli.app, _all_args(manifest_file, storyboard_file))
    assert result.exit_code == 0, result.output
    expected = [(name, "a") for name in _STAGES]
    expected.insert(4, ("warm_up", "-"))
    assert every_stage == [*expected, ("eval", "-")]
    assert "skipping holdout clips" in result.output and ": b" in result.output
    assert "final: skipped" in result.output and "render a: done" in result.output


def test_all_holdout_run(every_stage: list, manifest_file: Path, storyboard_file: Path) -> None:
    args = [*_all_args(manifest_file, storyboard_file), "--holdout-run", "--skip-fetch"]
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    stages = [name for name, _ in every_stage]
    assert "fetch" not in stages and stages.count("warm_up") == stages.count("holdout_log") == 1
    assert ("holdout_log", "a,b") in every_stage
    assert stages.index("holdout_log") < stages.index("reason")
    assert [c for n, c in every_stage if n == "render"] == ["a", "b"]


def test_all_stops_at_the_first_failure(
    every_stage: list,
    monkeypatch: pytest.MonkeyPatch,
    manifest_file: Path,
    storyboard_file: Path,
) -> None:
    from doorwatch.cues import stage as cues_stage

    def broken(clip, cfg, **kwargs):
        raise FileNotFoundError("run `doorwatch perceive` first")

    monkeypatch.setattr(cues_stage, "run_cues", broken)
    result = runner.invoke(cli.app, _all_args(manifest_file, storyboard_file))
    assert result.exit_code == 1, result.output
    assert "cues a: FAILED: run `doorwatch perceive` first" in result.output
    assert [name for name, _ in every_stage] == ["fetch", "ingest", "perceive"]


def test_all_passes_the_storyboard_on(
    every_stage: list,
    monkeypatch: pytest.MonkeyPatch,
    manifest_file: Path,
    storyboard_file: Path,
) -> None:
    from doorwatch.render import final_cut

    seen: list[Path | None] = []
    load = final_cut.load_final_cut

    def spy(path=None):
        seen.append(path)
        return load(path)

    monkeypatch.setattr(final_cut, "load_final_cut", spy)
    result = runner.invoke(cli.app, _all_args(manifest_file, storyboard_file))
    assert result.exit_code == 0, result.output
    assert seen == [storyboard_file]
