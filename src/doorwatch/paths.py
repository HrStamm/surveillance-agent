"""Every path of the repo in one place. Nothing here touches the disk except `ensure_dir`."""

import os
from pathlib import Path

from doorwatch.schemas import Stage


def repo_root() -> Path:
    env = os.environ.get("DOORWATCH_ROOT")
    if env:
        return Path(env).resolve()
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise RuntimeError("no pyproject.toml above the package; set DOORWATCH_ROOT")


def resolve(path: str | Path) -> Path:
    """Make a repo-relative path from a YAML file absolute. Absolute paths pass through."""
    path = Path(path)
    return path if path.is_absolute() else repo_root() / path


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def outputs_dir() -> Path:
    env = os.environ.get("DOORWATCH_OUTPUTS")
    return Path(env).resolve() if env else repo_root() / "outputs"


def configs_dir() -> Path:
    return repo_root() / "configs"


def default_config_path() -> Path:
    return configs_dir() / "default.yaml"


def manifest_path() -> Path:
    return configs_dir() / "clips.yaml"


def final_cut_config_path() -> Path:
    return configs_dir() / "final_cut.yaml"


def prompts_dir() -> Path:
    return configs_dir() / "prompts"


def fonts_dir() -> Path:
    return repo_root() / "assets" / "fonts"


def raw_dir() -> Path:
    return repo_root() / "data" / "raw"


def vetting_dir(clip_id: str) -> Path:
    return outputs_dir() / "vetting" / clip_id


def cache_dir(clip_id: str, variant: str | None = None) -> Path:
    base = outputs_dir() / "cache" / clip_id
    return base / "variants" / variant if variant else base


def source_video_path(clip_id: str) -> Path:
    return cache_dir(clip_id) / "source.mp4"


def stage_path(clip_id: str, stage: Stage, ext: str = "jsonl", variant: str | None = None) -> Path:
    return cache_dir(clip_id, variant) / f"{stage.value}.{ext}"


def stage_meta_path(clip_id: str, stage: Stage, variant: str | None = None) -> Path:
    return cache_dir(clip_id, variant) / f"{stage.value}.meta.json"


def windows_dir(clip_id: str, variant: str | None = None) -> Path:
    """The images the reasoner was shown, one or more per window."""
    return cache_dir(clip_id, variant) / "windows"


def detections_path(clip_id: str) -> Path:
    return cache_dir(clip_id) / "detections.jsonl"


def detections_meta_path(clip_id: str) -> Path:
    return cache_dir(clip_id) / "detections.meta.json"


def debug_dir() -> Path:
    return outputs_dir() / "debug"


def debug_video_path(clip_id: str) -> Path:
    return debug_dir() / f"{clip_id}_perception.mp4"


def debug_sheet_path(clip_id: str) -> Path:
    return debug_dir() / f"{clip_id}_perception_sheet.jpg"


def render_dir() -> Path:
    return outputs_dir() / "render"


def render_path(clip_id: str, variant: str | None = None) -> Path:
    name = f"{clip_id}__{variant}" if variant else clip_id
    return render_dir() / f"{name}.mp4"


def review_dir(clip_id: str, variant: str | None = None) -> Path:
    return outputs_dir() / "review" / (f"{clip_id}__{variant}" if variant else clip_id)


def eval_dir() -> Path:
    return outputs_dir() / "eval"


def eval_json_path() -> Path:
    return eval_dir() / "eval.json"


def results_md_path() -> Path:
    return eval_dir() / "results.md"


def timeline_plot_path(clip_id: str, variant: str | None = None) -> Path:
    suffix = f"__{variant}" if variant else ""
    return eval_dir() / f"timeline_{clip_id}{suffix}.png"


def cue_plot_path(clip_id: str) -> Path:
    return eval_dir() / f"cues_{clip_id}.png"


def decision_table_path(clip_id: str, variant: str | None = None) -> Path:
    suffix = f"__{variant}" if variant else ""
    return eval_dir() / f"decisions_{clip_id}{suffix}.md"


def device_benchmark_path() -> Path:
    return eval_dir() / "device_benchmark.json"


def holdout_log_path() -> Path:
    return eval_dir() / "holdout_runs.jsonl"


def final_dir() -> Path:
    return outputs_dir() / "final"


def final_video_path() -> Path:
    return final_dir() / "doorwatch_4x5.mp4"


def poster_path() -> Path:
    return final_dir() / "poster.png"


def final_json_path() -> Path:
    return final_dir() / "final.json"


def stills_dir() -> Path:
    return repo_root() / "assets" / "img"
