"""Typed mirror of `configs/default.yaml`, loading, overrides and per-stage config hashes."""

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from doorwatch import paths
from doorwatch.schemas import Stage

Unit = Annotated[float, Field(ge=0.0, le=1.0)]
Positive = Annotated[float, Field(gt=0.0)]
NonNegative = Annotated[float, Field(ge=0.0)]
PositiveInt = Annotated[int, Field(gt=0)]
NonNegativeInt = Annotated[int, Field(ge=0)]
Crf = Annotated[int, Field(ge=0, le=51)]


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class IngestConfig(_Section):
    max_long_side_px: PositiveInt
    crf: Crf


class TrackerConfig(_Section):
    lost_track_buffer_s: Positive
    track_activation_threshold: Unit
    minimum_consecutive_frames: PositiveInt
    high_conf_det_threshold: Unit


class OneEuroConfig(_Section):
    min_cutoff: Positive
    beta: NonNegative
    d_cutoff: Positive
    ref_box_height_px: Positive


class PerceptionConfig(_Section):
    backend: Literal["rfdetr_keypoint", "ultralytics_pose"]
    device: Literal["auto", "mps", "cuda", "cpu"]
    det_threshold: Unit
    batch_size: PositiveInt
    min_keypoint_conf: Unit
    skeleton_min_joints: Annotated[int, Field(ge=1, le=17)]
    dedup_iou: Unit
    dedup_containment: Unit
    min_track_age_s: NonNegative
    hold_lost_frames: NonNegativeInt
    motion_downscale_px: PositiveInt
    tracker: TrackerConfig
    one_euro: OneEuroConfig


class CuesConfig(_Section):
    dwell_suspicious_s: Positive
    dwell_cue_only_s: Positive
    crouch_min_s: Positive
    crouch_knee_angle_deg: Annotated[float, Field(gt=0.0, le=180.0)]
    crouch_hip_ratio: Unit
    arm_raised_min_s: Positive
    strike_speed_torso_per_s: Positive
    speed_median_frames: PositiveInt
    strike_refractory_s: NonNegative
    repeated_strikes_n: PositiveInt
    repeated_strikes_window_s: Positive
    look_around_reversals: PositiveInt
    look_around_window_s: Positive
    look_around_min_swing: NonNegative
    sneak_min_speed_torso_per_s: NonNegative
    hands_at_lock_s: Positive
    motion_trigger: Unit
    motion_min_s: NonNegative
    release_s: NonNegative
    torso_window_s: Positive
    body_speed_window_s: Positive
    crouch_history_s: Positive


class ReasonerConfig(_Section):
    backend: Literal["ollama", "anthropic", "rules"]
    model: str
    candidates: list[str]
    schedule: Literal["live_sim", "dense"]
    trigger: Literal["track_or_motion"]
    window_s: Positive
    stride_s: Positive
    frames_per_window: PositiveInt
    frame_long_side_px: PositiveInt
    layout: Literal["contact_sheet", "multi_image"]
    small_person_frac: Unit
    crop_expand: Annotated[float, Field(ge=1.0)]
    pass_cue_hints: bool
    temperature: NonNegative
    think: bool
    keep_alive: str
    max_retries: NonNegativeInt
    timeout_s: Positive
    prompt_file: str


class FusionConfig(_Section):
    suspicious_conf: Unit
    alert_conf: Unit
    alert_conf_single: Unit
    votes_window: PositiveInt
    votes_needed: PositiveInt
    deescalate_normal_votes: PositiveInt
    deescalate_conf: Unit
    idle_after_s: NonNegative
    risk_ema_tau_s: Positive
    risk_target_normal: Unit
    risk_target_suspicious: Unit
    risk_target_break_in: Unit
    risk_cue_bonus: Unit
    risk_alert_floor: Unit
    risk_band_normal_max: Unit
    risk_band_suspicious_max: Unit


class RenderConfig(_Section):
    lang: Literal["da", "en"]
    canvas: tuple[PositiveInt, PositiveInt]
    fps: PositiveInt
    cctv_dressing: bool
    show_evidence_text: bool
    blur_faces: bool
    device_label: str | None
    camera_label: str
    trail_s: NonNegative
    activity_min_hold_s: NonNegative
    crossfade_frames: NonNegativeInt
    ease_tau_s: Positive
    alert_flash_frames: NonNegativeInt
    min_change_interval_s: NonNegative
    max_cue_chips: PositiveInt
    zone_fill_max_area: Unit
    crf: Crf


class AblationRow(_Section):
    id: str
    label: str
    set: dict[str, Any]


class Config(_Section):
    ingest: IngestConfig
    perception: PerceptionConfig
    cues: CuesConfig
    reasoner: ReasonerConfig
    fusion: FusionConfig
    render: RenderConfig
    ablation: list[AblationRow]


def load_config(path: Path | None = None, overrides: Mapping[str, Any] | None = None) -> Config:
    path = path or paths.default_config_path()
    cfg = Config.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    return apply_overrides(cfg, overrides) if overrides else cfg


def apply_overrides(cfg: Config, overrides: Mapping[str, Any]) -> Config:
    """Return a re-validated copy with dotted keys (`reasoner.model`) replaced."""
    data = cfg.model_dump()
    for key, value in overrides.items():
        *parents, leaf = key.split(".")
        node: Any = data
        for part in parents:
            node = node.get(part) if isinstance(node, dict) else None
        if not isinstance(node, dict) or leaf not in node:
            raise KeyError(f"unknown config key: {key}")
        node[leaf] = value
    return Config.model_validate(data)


def variant_config(cfg: Config, row_id: str) -> Config:
    for row in cfg.ablation:
        if row.id == row_id:
            return apply_overrides(cfg, row.set)
    raise KeyError(f"unknown ablation row: {row_id}")


def default_row_id(cfg: Config) -> str:
    for row in cfg.ablation:
        if not row.set:
            return row.id
    raise ValueError("no ablation row with an empty `set`")


def prompt_sha(cfg: Config) -> str:
    """sha256 of the prompt file's bytes, or "missing" if there is no such file."""
    path = paths.resolve(cfg.reasoner.prompt_file)
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "missing"


def config_hash(cfg: Config, stage: Stage | Literal["all"]) -> str:
    """sha256 of the canonical JSON of the config parts that affect `stage`."""
    data = cfg.model_dump(mode="json")
    parts: dict[str, Any]
    if stage == "all":
        parts = {k: v for k, v in data.items() if k not in ("render", "ablation")}
        parts["prompt_sha"] = prompt_sha(cfg)
    else:
        stage = Stage(stage)
        parts = {stage.value: data[stage.value]}
        if stage is Stage.CUES:
            parts["perception.min_keypoint_conf"] = cfg.perception.min_keypoint_conf
        elif stage is Stage.REASONER:
            parts["prompt_sha"] = prompt_sha(cfg)
    canonical = json.dumps(parts, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
