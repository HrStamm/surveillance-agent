from doorwatch import paths
from doorwatch.schemas import Stage


def test_root_override(monkeypatch, tmp_path):
    monkeypatch.setenv("DOORWATCH_ROOT", str(tmp_path))
    assert paths.repo_root() == tmp_path.resolve()
    assert paths.default_config_path() == tmp_path.resolve() / "configs" / "default.yaml"


def test_root_default(monkeypatch):
    monkeypatch.delenv("DOORWATCH_ROOT", raising=False)
    assert (paths.repo_root() / "pyproject.toml").is_file()


def test_outputs_override(monkeypatch, tmp_path):
    monkeypatch.setenv("DOORWATCH_OUTPUTS", str(tmp_path))
    assert paths.outputs_dir() == tmp_path.resolve()
    assert paths.holdout_log_path() == tmp_path.resolve() / "eval" / "holdout_runs.jsonl"
    monkeypatch.delenv("DOORWATCH_OUTPUTS")
    assert paths.outputs_dir() == paths.repo_root() / "outputs"


def test_cache_namespaces():
    base = paths.outputs_dir() / "cache" / "clip"
    variant = base / "variants" / "A"
    assert paths.cache_dir("clip") == base
    assert paths.cache_dir("clip", "A") == variant
    assert paths.source_video_path("clip") == base / "source.mp4"
    assert paths.stage_path("clip", Stage.CUES) == base / "cues.jsonl"
    assert paths.stage_path("clip", Stage.REASONER, "json", "A") == variant / "reasoner.json"
    assert paths.stage_meta_path("clip", Stage.FUSION, "A") == variant / "fusion.meta.json"
    assert not base.exists()


def test_resolve(tmp_path):
    assert paths.resolve("data/raw/x.mp4") == paths.raw_dir() / "x.mp4"
    assert paths.resolve(tmp_path) == tmp_path
    assert paths.ensure_dir(tmp_path / "a" / "b").is_dir()


def test_perception_paths():
    cache = paths.cache_dir("clip")
    assert paths.detections_path("clip") == cache / "detections.jsonl"
    assert paths.detections_meta_path("clip") == cache / "detections.meta.json"
    debug = paths.outputs_dir() / "debug"
    assert paths.debug_video_path("clip") == debug / "clip_perception.mp4"
    assert paths.debug_sheet_path("clip") == debug / "clip_perception_sheet.jpg"
    assert paths.device_benchmark_path() == paths.eval_dir() / "device_benchmark.json"


def test_stage_output_paths():
    assert paths.cue_plot_path("clip") == paths.eval_dir() / "cues_clip.png"
    assert paths.decision_table_path("clip") == paths.eval_dir() / "decisions_clip.md"
    assert paths.decision_table_path("clip", "A") == paths.eval_dir() / "decisions_clip__A.md"
    assert paths.windows_dir("clip") == paths.cache_dir("clip") / "windows"
    assert paths.windows_dir("clip", "A") == paths.cache_dir("clip", "A") / "windows"


def test_render_and_review_paths():
    assert paths.render_path("clip") == paths.render_dir() / "clip.mp4"
    assert paths.render_path("clip", "A") == paths.render_dir() / "clip__A.mp4"
    assert paths.review_dir("clip") == paths.outputs_dir() / "review" / "clip"
    assert paths.review_dir("clip", "A") == paths.outputs_dir() / "review" / "clip__A"


def test_eval_paths():
    assert paths.eval_json_path() == paths.eval_dir() / "eval.json"
    assert paths.results_md_path() == paths.eval_dir() / "results.md"
    assert paths.timeline_plot_path("clip") == paths.eval_dir() / "timeline_clip.png"
    assert paths.timeline_plot_path("clip", "A") == paths.eval_dir() / "timeline_clip__A.png"


def test_final_paths():
    assert paths.final_json_path() == paths.final_dir() / "final.json"
    assert paths.stills_dir() == paths.repo_root() / "assets" / "img"
