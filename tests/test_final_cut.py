"""The final cut on two synthetic clips with synthetic caches: no model, no footage."""

# The fixtures imported from `test_stages` are redefined as test arguments.
# ruff: noqa: F811

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from doorwatch import paths
from doorwatch.config import apply_overrides
from doorwatch.cues import stage as cues_stage
from doorwatch.fusion import stage as fusion_stage
from doorwatch.io import cache, video
from doorwatch.io.ingest import run_ingest
from doorwatch.io.manifest import ClipSource, Zones
from doorwatch.perception import stage as perception_stage
from doorwatch.perception.base import PoseResult
from doorwatch.render import final_cut, stage
from doorwatch.render.compositor import iter_composited
from doorwatch.schemas import Activity, Stage, State
from test_stages import FPS, HEIGHT, N_FRAMES, WIDTH, FakeBackend, _reason, dense  # noqa: F401

T = 6  # transition frames
SEG1, SEG2, CARD = 120, 60, 75  # 4 s and 2 s at 30 fps, and a 2.5 s end card


def _make_clip(clip_id: str, raw: Path, make_frames, standing_kpts, cfg, alert: bool):
    with video.VideoWriter(raw, WIDTH, HEIGHT, FPS) as writer:
        for frame in make_frames(N_FRAMES):
            writer.write(frame)
    clip = ClipSource(
        id=clip_id,
        file=str(raw),
        page="https://example.org/clip",
        download=None,
        licence="test licence",
        licence_checked=None,
        publish_ok=True,
        sha256=None,
        staged=True,
        camera="static",
        baked_overlay=False,
        use_range_s=None,
        zones=Zones(entry=None, lock=None),
    )
    run_ingest(clip, cfg)
    kpts = standing_kpts(160, 170, 140)
    person = PoseResult.create(
        [[120, 30, 200, 175]],
        [0.9],
        [[(x, y) for x, y, _ in kpts]],
        [[c for *_, c in kpts]],
    )
    perception_stage.run_perception(clip, cfg, backend=FakeBackend(person))
    cues_stage.run_cues(clip, cfg)
    _reason(clip, cfg, Activity.WAITING)
    fusion_stage.run_fusion(clip, cfg)
    # hand-written states: the meta stays, so they count as fresh
    states = [
        s.model_copy(
            update={
                "state": State.ALERT if alert and s.frame_idx >= 20 else State.NORMAL,
                "alert_since_t": 2.0 if alert and s.frame_idx >= 20 else None,
            }
        )
        for s in fusion_stage.load_states(clip_id)
    ]
    cache.write_jsonl(paths.stage_path(clip_id, Stage.FUSION), states)
    return clip


@pytest.fixture
def sources(tmp_path, make_frames, standing_kpts, dense) -> dict[str, ClipSource]:
    """`first` reaches ALERT at 2 s, `second` stays NORMAL."""
    return {
        name: _make_clip(
            name, tmp_path / f"{name}.mp4", make_frames, standing_kpts, dense, name == "first"
        )
        for name in ("first", "second")
    }


def _write_eval(first: str = "ALERT", **outcomes: str) -> None:
    clips = [
        {
            "clip_id": name,
            "outcome": outcomes.get(name, "correct"),
            "expected_max_state": expected,
            "reached_max_state": reached,
        }
        for name, expected, reached in (
            ("first", first, "ALERT"),
            ("second", "NORMAL", "NORMAL"),
        )
    ]
    cache.write_json(
        paths.eval_json_path(), {"default_row": "C", "rows": [{"row_id": "C", "clips": clips}]}
    )


# The tests' own storyboard: the real one names real clips and may change.
STORYBOARD = """
output: unused.mp4
poster: unused.png
fps: 30
intro_text: null
transition_frames: 6
poster_after_alert_s: 0.5
segments:
  - {clip_id: null, end_s: 9.0, tag: "KLIP 1"}
end_card:
  duration_s: 2.5
  lines:
    - {text: "{clips} · {alerts} · {false_alarms}", when: always}
    - {text: "Kører lokalt på {device_label}", when: local_device}
    - {text: "Proof of concept · iscenesatte optagelser", when: staged}
"""


def _storyboard(tmp_path: Path, **changes) -> final_cut.FinalCutConfig:
    path = tmp_path / "storyboard.yaml"
    path.write_text(STORYBOARD, encoding="utf-8")
    return final_cut.load_final_cut(path).model_copy(
        update={
            "output": str(tmp_path / "out" / "final.mp4"),
            "poster": str(tmp_path / "out" / "poster.png"),
            "segments": [
                final_cut.Segment(clip_id="first", end_s=4.0, tag="KLIP 1"),
                final_cut.Segment(clip_id="second", end_s=2.0, tag="KLIP 2"),
            ],
            **changes,
        }
    )


@pytest.fixture
def written(monkeypatch) -> list[np.ndarray]:
    """Every frame handed to the encoder."""
    frames: list[np.ndarray] = []
    write = video.VideoWriter.write

    def spy(self, frame):
        if self.path.name == "final.mp4":
            frames.append(frame.copy())
        write(self, frame)

    monkeypatch.setattr(video.VideoWriter, "write", spy)
    return frames


def test_build_final(tmp_path, sources, dense, written):
    _write_eval()
    stills = tmp_path / "stills"
    summary = final_cut.build_final(dense, _storyboard(tmp_path), sources, stills_dir=stills)

    assert summary.video.ok and stage.verify_video(summary.output).ok
    # transitions overlap the start of the incoming part, so they add no frames
    assert summary.n_frames == SEG1 + SEG2 + CARD == len(written)
    assert video.probe(summary.output, count_frames=True).n_frames == summary.n_frames
    assert summary.duration_s == pytest.approx(summary.n_frames / 30)

    def composited(clip_id: str, tag: str, end_s: float) -> list[np.ndarray]:
        inputs = stage.build_inputs(sources[clip_id], dense, tag=tag)
        frames = video.iter_frames(paths.source_video_path(clip_id))
        return list(iter_composited(inputs, frames, dense.render, end_s=end_s))

    one, two = composited("first", "KLIP 1", 4.0), composited("second", "KLIP 2", 2.0)
    assert np.array_equal(written[0], one[0])  # no fade at the start
    assert np.array_equal(written[SEG1 - 1], one[-1])
    assert not np.array_equal(written[SEG1], two[0]) and not np.array_equal(written[SEG1], one[-1])
    assert np.array_equal(written[SEG1 + T], two[T])
    card = final_cut.end_card(summary.end_card_lines)
    assert np.array_equal(written[-1], card)
    assert not np.array_equal(written[SEG1 + SEG2], card)

    first, second = summary.segments
    assert (first.n_frames, second.n_frames) == (SEG1, SEG2)
    assert (first.max_state_shown, first.alert_t_shown) == (State.ALERT, 2.0)
    assert (second.max_state_shown, second.alert_t_shown) == (State.NORMAL, None)
    assert first.state_settled and second.state_settled
    assert first.licence == "test licence" and first.expected_max_state is State.ALERT
    assert (summary.clips, summary.alerts, summary.false_alarms) == (2, 1, 0)
    assert summary.end_card_lines[0] == "2 klip · 1 alarm · 0 falske alarmer"
    assert summary.matches_eval
    assert summary.first_frame_persons + summary.first_frame_provisional == 1
    assert any("outside" in w for w in summary.warnings)

    # the poster is the composited frame half a second after the alert at source frame 20
    with Image.open(summary.poster) as poster:
        assert poster.format == "PNG" and poster.size == (1080, 1350)
        assert np.array_equal(np.array(poster), one[60 + 15])
    assert sorted(p.name for p in stills.iterdir()) == [
        "still_alert.jpg",
        "still_calm.jpg",
        "still_endcard.jpg",
    ]
    for path in summary.stills:
        with Image.open(path) as still:
            assert still.format == "JPEG" and still.size == (540, 675)
    saved = json.loads(paths.final_json_path().read_text())
    assert saved["alerts"] == 1 and saved["segments"][0]["clip_id"] == "first"


def test_false_alarm_device_line_and_staged_line(tmp_path, sources, dense):
    _write_eval("NORMAL")
    fc = _storyboard(tmp_path)

    unlabelled = apply_overrides(dense, {"render.device_label": None})
    summary = final_cut.build_final(unlabelled, fc, sources)
    assert summary.false_alarms == 1
    assert summary.end_card_lines == [
        "2 klip · 1 alarm · 1 falsk alarm",
        "Proof of concept · iscenesatte optagelser",
    ]

    labelled = apply_overrides(dense, {"render.device_label": "en testmaskine"})
    summary = final_cut.build_final(labelled, fc, sources)
    assert summary.end_card_lines[1] == "Kører lokalt på en testmaskine"

    unstaged = {k: v.model_copy(update={"staged": False}) for k, v in sources.items()}
    summary = final_cut.build_final(labelled, fc, unstaged)
    assert not any("iscenesatte" in line for line in summary.end_card_lines)

    meta = cache.read_meta("second", Stage.REASONER)
    remote = meta.model_copy(update={"extra": {**meta.extra, "backend": "anthropic"}})
    cache.write_json(paths.stage_meta_path("second", Stage.REASONER), remote)
    summary = final_cut.build_final(labelled, fc, sources)
    assert not any("lokalt" in line for line in summary.end_card_lines)


def test_no_alert_warns_and_a_later_state_is_reported(tmp_path, sources, dense):
    _write_eval()
    segments = [final_cut.Segment(clip_id="first", end_s=1.5, tag="KLIP 1")]
    summary = final_cut.build_final(dense, _storyboard(tmp_path, segments=segments), sources)
    assert summary.alerts == 0 and not summary.matches_eval
    assert any("only after the cut" in w for w in summary.warnings)
    assert any("no shown segment reaches ALERT" in w for w in summary.warnings)

    unsettled = [final_cut.Segment(clip_id="first", end_s=2.5, tag="KLIP 1")]
    summary = final_cut.build_final(dense, _storyboard(tmp_path, segments=unsettled), sources)
    assert not summary.segments[0].state_settled


def test_refusals(tmp_path, sources, dense):
    fc = _storyboard(tmp_path)

    def refused(match: str, storyboard=fc, clips=sources, cfg=dense) -> None:
        with pytest.raises(final_cut.FinalCutError, match=match):
            final_cut.build_final(cfg, storyboard, clips)

    refused("doorwatch eval")
    _write_eval(second="not_run")
    refused("no result for second")
    _write_eval()
    private = {**sources, "second": sources["second"].model_copy(update={"publish_ok": False})}
    refused("publish_ok", clips=private)
    empty = [final_cut.Segment(clip_id=None, end_s=4.0, tag="KLIP 1")]
    refused("no clip_id", _storyboard(tmp_path, segments=empty))
    refused("unknown clip id", clips={"first": sources["first"]})
    refused("fps", _storyboard(tmp_path, fps=25))
    refused("doorwatch fuse", cfg=apply_overrides(dense, {"fusion.alert_conf": 0.99}))
    assert not (tmp_path / "out").exists()


def test_intro_text_only_when_set(tmp_path, sources, dense, written):
    _write_eval()
    final_cut.build_final(dense, _storyboard(tmp_path), sources)
    plain = written.copy()
    written.clear()
    final_cut.build_final(dense, _storyboard(tmp_path, intro_text="Et kamera"), sources)
    assert not np.array_equal(written[0], plain[0])
    assert np.array_equal(written[60], plain[60])


def test_load_final_cut_rejects_unknown_keys(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("output: x\nsurprise: 1\n")
    with pytest.raises(final_cut.FinalCutError, match="could not load"):
        final_cut.load_final_cut(bad)
