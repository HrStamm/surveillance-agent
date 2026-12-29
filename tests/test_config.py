import pytest
import yaml
from pydantic import ValidationError

from doorwatch import paths
from doorwatch.config import (
    apply_overrides,
    config_hash,
    default_row_id,
    load_config,
    prompt_sha,
    variant_config,
)
from doorwatch.schemas import Stage


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("perception.backend", "rfdetr_keypoint"),
        ("perception.det_threshold", 0.4),
        ("perception.batch_size", 8),
        ("perception.tracker.lost_track_buffer_s", 1.5),
        ("perception.one_euro.beta", 0.05),
        ("perception.skeleton_min_joints", 8),
        ("perception.tracker.high_conf_det_threshold", 0.5),
        ("cues.torso_window_s", 1.0),
        ("cues.body_speed_window_s", 0.5),
        ("cues.crouch_history_s", 1.0),
        ("cues.dwell_suspicious_s", 8.0),
        ("cues.strike_speed_torso_per_s", 4.0),
        ("cues.motion_trigger", 0.02),
        ("reasoner.window_s", 2.0),
        ("reasoner.frames_per_window", 4),
        ("reasoner.temperature", 0),
        ("fusion.alert_conf", 0.60),
        ("fusion.alert_conf_single", 0.80),
        ("fusion.risk_ema_tau_s", 0.6),
        ("fusion.risk_band_normal_max", 0.33),
        ("fusion.risk_band_suspicious_max", 0.66),
        ("render.canvas", (1080, 1350)),
        ("render.fps", 30),
        ("render.device_label", None),
    ],
)
def test_spec_starting_values(cfg, key, value):
    node = cfg
    for part in key.split("."):
        node = getattr(node, part)
    assert node == value


def test_config_mirrors_yaml(cfg):
    raw = yaml.safe_load(paths.default_config_path().read_text(encoding="utf-8"))
    dumped = cfg.model_dump(mode="json")
    assert dumped == raw


def test_unknown_key_in_file_rejected(tmp_path):
    raw = yaml.safe_load(paths.default_config_path().read_text(encoding="utf-8"))
    raw["fusion"]["surprise"] = 1
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(path)


def test_overrides(cfg):
    new = load_config(
        overrides={"reasoner.model": "m", "perception.tracker.lost_track_buffer_s": 3.0}
    )
    assert new.reasoner.model == "m"
    assert new.perception.tracker.lost_track_buffer_s == 3.0
    assert cfg.reasoner.model != "m"
    with pytest.raises(ValidationError):
        cfg.fusion.alert_conf = 0.1


@pytest.mark.parametrize("key", ["reasoner.modle", "nope.model", "reasoner.model.x"])
def test_override_unknown_key(cfg, key):
    with pytest.raises(KeyError, match=key):
        apply_overrides(cfg, {key: 1})


@pytest.mark.parametrize("override", [{"fusion.alert_conf": 1.5}, {"reasoner.backend": "magic"}])
def test_override_bad_value(cfg, override):
    with pytest.raises(ValueError):
        apply_overrides(cfg, override)


def test_hash_stable_and_scoped(cfg):
    for stage in [*Stage, "all"]:
        assert config_hash(cfg, stage) == config_hash(load_config(), stage)
        assert len(config_hash(cfg, stage)) == 64
    changed = apply_overrides(cfg, {"fusion.alert_conf": 0.7})
    assert config_hash(changed, Stage.FUSION) != config_hash(cfg, Stage.FUSION)
    assert config_hash(changed, "all") != config_hash(cfg, "all")
    assert config_hash(changed, Stage.PERCEPTION) == config_hash(cfg, Stage.PERCEPTION)


def test_hash_dependencies(cfg):
    changed = apply_overrides(cfg, {"perception.min_keypoint_conf": 0.5})
    assert config_hash(changed, Stage.CUES) != config_hash(cfg, Stage.CUES)
    rendered = apply_overrides(cfg, {"render.lang": "en"})
    assert config_hash(rendered, "all") == config_hash(cfg, "all")


def test_reasoner_hash_follows_prompt_content(tmp_path):
    prompt = tmp_path / "prompt.md"
    cfg = load_config(overrides={"reasoner.prompt_file": str(prompt)})
    assert prompt_sha(cfg) == "missing"
    prompt.write_text("one", encoding="utf-8")
    first = config_hash(cfg, Stage.REASONER)
    prompt.write_text("two", encoding="utf-8")
    assert config_hash(cfg, Stage.REASONER) != first


def test_ablation_rows(cfg):
    assert variant_config(cfg, "A").reasoner.backend == "rules"
    assert variant_config(cfg, "B").reasoner.pass_cue_hints is False
    assert default_row_id(cfg) == "C"
    assert variant_config(cfg, "C") == cfg
    with pytest.raises(KeyError, match="Z"):
        variant_config(cfg, "Z")
