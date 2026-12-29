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

# Every key of the YAML in spec section 8. Values are tunable, so only the types are pinned.
SPEC_KEYS = {
    str: (
        "perception.backend "
        "perception.device "
        "reasoner.backend "
        "reasoner.model "
        "reasoner.schedule "
        "reasoner.trigger "
        "reasoner.layout "
        "reasoner.prompt_file "
        "render.lang "
    ),
    int: (
        "perception.batch_size "
        "perception.hold_lost_frames "
        "perception.tracker.minimum_consecutive_frames "
        "cues.repeated_strikes_n "
        "cues.look_around_reversals "
        "cues.speed_median_frames "
        "reasoner.frames_per_window "
        "reasoner.frame_long_side_px "
        "fusion.votes_window "
        "fusion.votes_needed "
        "fusion.deescalate_normal_votes "
        "render.fps "
    ),
    float: (
        "perception.det_threshold "
        "perception.min_keypoint_conf "
        "perception.min_track_age_s "
        "perception.tracker.lost_track_buffer_s "
        "perception.tracker.track_activation_threshold "
        "perception.one_euro.min_cutoff "
        "perception.one_euro.beta "
        "perception.one_euro.d_cutoff "
        "cues.dwell_suspicious_s "
        "cues.dwell_cue_only_s "
        "cues.crouch_min_s "
        "cues.strike_speed_torso_per_s "
        "cues.repeated_strikes_window_s "
        "cues.look_around_window_s "
        "cues.hands_at_lock_s "
        "cues.motion_trigger "
        "cues.motion_min_s "
        "reasoner.window_s "
        "reasoner.stride_s "
        "reasoner.temperature "
        "fusion.suspicious_conf "
        "fusion.alert_conf "
        "fusion.alert_conf_single "
        "fusion.risk_ema_tau_s "
    ),
    bool: (
        "reasoner.pass_cue_hints render.cctv_dressing render.show_evidence_text render.blur_faces "
    ),
    tuple: ("render.canvas "),
    (str, type(None)): ("render.device_label "),
}


@pytest.mark.parametrize(
    ("key", "kind"), [(key, kind) for kind, keys in SPEC_KEYS.items() for key in keys.split()]
)
def test_spec_keys_exist_with_their_type(cfg, key, kind):
    node = cfg
    for part in key.split("."):
        node = getattr(node, part)
    assert isinstance(node, kind)


def test_fixed_facts(cfg):
    assert cfg.render.canvas == (1080, 1350)
    assert cfg.render.fps == 30
    assert cfg.render.zone_fill_max_area == 0.25
    assert cfg.render.lang in ("da", "en")
    assert paths.resolve(cfg.reasoner.prompt_file).is_file()
    assert cfg.reasoner.frames_per_window == 4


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
