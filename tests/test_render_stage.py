"""The render stage on a synthetic clip with synthetic caches: no model, no footage."""

# The fixtures imported from `test_stages` are redefined as test arguments.
# ruff: noqa: F811

import subprocess
import sys

import pytest
from PIL import Image

from doorwatch import paths
from doorwatch.config import apply_overrides
from doorwatch.cues import stage as cues_stage
from doorwatch.fusion import stage as fusion_stage
from doorwatch.io import cache, video
from doorwatch.render import stage
from doorwatch.schemas import Activity, Stage, State
from test_stages import N_FRAMES, StaleError, _reason, clip, dense, ingested  # noqa: F401

# 60 source frames at 10 fps make 180 output frames at 30 fps.
N_OUT = 180


@pytest.fixture
def fused(clip, dense):
    cues_stage.run_cues(clip, dense)
    _reason(clip, dense, Activity.WAITING)
    fusion_stage.run_fusion(clip, dense)
    return clip


def _set_two_changes(clip_id: str) -> None:
    """NORMAL, SUSPICIOUS from source frame 20, ALERT from source frame 40."""
    states = [
        s.model_copy(
            update={
                "state": State.ALERT
                if s.frame_idx >= 40
                else State.SUSPICIOUS
                if s.frame_idx >= 20
                else State.NORMAL,
                "alert_since_t": 4.0 if s.frame_idx >= 40 else None,
            }
        )
        for s in fusion_stage.load_states(clip_id)
    ]
    cache.write_jsonl(paths.stage_path(clip_id, Stage.FUSION), states)


def test_render_writes_a_postable_video_and_caches_it(fused, dense):
    first = stage.run_render(fused, dense)
    assert not first.cached and first.path == paths.render_path(fused.id)
    assert (first.n_frames, first.fps, first.seconds) == (N_OUT, 30, N_FRAMES / 10)
    check = stage.verify_video(first.path)
    assert check.ok and (check.width, check.height) == (1080, 1350)
    assert video.probe(first.path, count_frames=True).n_frames == N_OUT

    again = stage.run_render(fused, dense)
    assert again.cached and again.n_frames == N_OUT
    assert not stage.run_render(fused, dense, tag="KLIP 2").cached
    assert stage.run_render(fused, dense, tag="KLIP 2").cached
    assert not stage.run_render(fused, dense, tag="KLIP 2", force=True).cached
    moved = fused.model_copy(update={"baked_overlay": True})
    assert not stage.run_render(moved, dense, tag="KLIP 2").cached


def test_verify_video_rejects_another_size(ingested):
    check = stage.verify_video(paths.source_video_path(ingested.id))
    assert not check.ok and check.describe().endswith("FAIL")


def test_stale_states_raise(fused, dense):
    changed = apply_overrides(dense, {"fusion.alert_conf": 0.99})
    with pytest.raises(StaleError, match="doorwatch fuse"):
        stage.run_render(fused, changed)
    with pytest.raises(StaleError, match="--variant x"):
        stage.run_render(fused, dense, variant="x")


def test_variant_has_its_own_output_and_meta(fused, dense):
    stage.run_render(fused, dense)
    default = paths.render_path(fused.id).read_bytes()
    _reason(fused, dense, Activity.LOITERING, variant="x")
    fusion_stage.run_fusion(fused, dense, variant="x")
    summary = stage.run_render(fused, dense, variant="x")
    assert not summary.cached and summary.path.name == f"{fused.id}__x.mp4"
    assert paths.stage_meta_path(fused.id, Stage.RENDER, "x").is_file()
    assert paths.render_path(fused.id).read_bytes() == default


def test_render_imports_no_model_library(fused):
    code = f"""
import sys
from doorwatch.config import apply_overrides, load_config
from doorwatch.io.manifest import ClipSource
from doorwatch.render.stage import run_render

clip = ClipSource.model_validate_json({fused.model_dump_json()!r})
cfg = apply_overrides(load_config(), {{"reasoner.schedule": "dense"}})
assert not run_render(clip, cfg).cached
print(",".join(m for m in ("torch", "rfdetr", "ultralytics", "ollama") if m in sys.modules))
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == ""


def test_review_frames(fused, dense):
    _set_two_changes(fused.id)
    stage.run_render(fused, dense)
    review = stage.write_review_frames(fused, dense)
    names = [p.name for p in review.frames]
    # source frames 20 and 40 first appear at output frames 60 and 120
    assert names == [
        "f0000_start.png",
        "f0045_25pct.png",
        "f0058_change_NORMAL_SUSPICIOUS_m2.png",
        "f0059_change_NORMAL_SUSPICIOUS_m1.png",
        "f0060_change_NORMAL_SUSPICIOUS_p1.png",
        "f0061_change_NORMAL_SUSPICIOUS_p2.png",
        "f0090_50pct.png",
        "f0118_change_SUSPICIOUS_ALERT_m2.png",
        "f0119_change_SUSPICIOUS_ALERT_m1.png",
        "f0120_change_SUSPICIOUS_ALERT_p1.png",
        "f0121_change_SUSPICIOUS_ALERT_p2.png",
        "f0179_end.png",
    ]
    assert review.frames[0].parent == paths.review_dir(fused.id)
    with Image.open(review.sheet) as sheet:
        assert sheet.width == 5 * 360 and sheet.height == 3 * (450 + 30)
    with Image.open(review.small) as small:
        assert small.size == (360, 450)


def test_review_needs_a_render(fused, dense):
    with pytest.raises(FileNotFoundError, match="doorwatch render"):
        stage.write_review_frames(fused, dense)
