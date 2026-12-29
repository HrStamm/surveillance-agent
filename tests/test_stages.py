"""The cue, reasoning and fusion stages on a synthetic clip: no model, no footage."""

import json
import math
from collections.abc import Sequence
from pathlib import Path

import pytest
from PIL import Image

from doorwatch import paths
from doorwatch.config import Config, apply_overrides
from doorwatch.cues import stage as cues_stage
from doorwatch.fusion import stage as fusion_stage
from doorwatch.fusion.state_machine import max_state
from doorwatch.io import video
from doorwatch.io.ingest import run_ingest
from doorwatch.io.manifest import ClipSource, Zones
from doorwatch.perception import stage as perception_stage
from doorwatch.perception.base import PoseResult
from doorwatch.reasoning import stage as reasoning_stage
from doorwatch.reasoning.base import ReasonerReply, ReasonerRequest
from doorwatch.schemas import Activity, ReasonerOutput, RiskLevel

N_FRAMES, FPS, WIDTH, HEIGHT = 60, 10, 320, 180
PERSON_FRAMES = 45  # ticks at t = 1..4 s see a person, those at 5 and 6 s do not
LATENCY_S = 2.5
StaleError = cues_stage.StaleUpstreamError


class FakeBackend:
    name = "rfdetr_keypoint"
    model_id = "fake"
    device = "cpu"

    def __init__(self, person: PoseResult) -> None:
        self._person = person
        self._next = 0

    def predict(self, frames: Sequence) -> list[PoseResult]:
        start, self._next = self._next, self._next + len(frames)
        return [
            self._person if i < PERSON_FRAMES else PoseResult.empty()
            for i in range(start, self._next)
        ]


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


class FakeReasoner:
    backend = "ollama"
    model = "fake-vlm"
    is_local = True

    def __init__(self, clock: FakeClock, activities: Sequence[Activity]) -> None:
        self.clock = clock
        self.activities = list(activities)
        self.requests: list[ReasonerRequest] = []

    def warm_up(self) -> None:
        pass

    def decide(self, request: ReasonerRequest) -> ReasonerReply:
        activity = self.activities[len(self.requests) % len(self.activities)]
        self.requests.append(request)
        self.clock.now += LATENCY_S
        output = ReasonerOutput(activity=activity, confidence=0.9, evidence="a | b")
        return ReasonerReply(output=output, raw=output.model_dump_json(), attempts=1, valid=True)


@pytest.fixture
def dense(cfg) -> Config:
    return apply_overrides(cfg, {"reasoner.schedule": "dense"})


@pytest.fixture
def ingested(tmp_path: Path, make_frames, cfg) -> ClipSource:
    raw = tmp_path / "raw.mp4"
    with video.VideoWriter(raw, WIDTH, HEIGHT, FPS) as writer:
        for frame in make_frames(N_FRAMES):
            writer.write(frame)
    w, h = float(WIDTH), float(HEIGHT)
    zone = [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)]
    source = ClipSource(
        id="synthetic",
        file=str(raw),
        page=None,
        download=None,
        licence="test",
        licence_checked=None,
        publish_ok=False,
        sha256=None,
        staged=True,
        camera="static",
        baked_overlay=False,
        use_range_s=None,
        zones=Zones(entry=zone, lock=None),
    )
    run_ingest(source, cfg)
    return source


@pytest.fixture
def clip(ingested, cfg, standing_kpts) -> ClipSource:
    """Ingested and perceived."""
    kpts = standing_kpts(160, 170, 140)
    person = PoseResult.create(
        [[120, 30, 200, 175]],
        [0.9],
        [[(x, y) for x, y, _ in kpts]],
        [[c for *_, c in kpts]],
    )
    perception_stage.run_perception(ingested, cfg, backend=FakeBackend(person))
    return ingested


def _reason(clip, cfg, *activities, **kwargs):
    clock = FakeClock()
    fake = FakeReasoner(clock, activities or [Activity.WAITING])
    summary = reasoning_stage.run_reasoning(clip, cfg, reasoner=fake, clock=clock, **kwargs)
    return summary, fake


def test_cues(clip, cfg) -> None:
    first = cues_stage.run_cues(clip, cfg)
    events = cues_stage.load_cues(clip.id)
    assert not first.cached and first.n_events == len(events) > 0
    assert sum(first.counts.values()) == sum(e.active for e in events)
    assert cues_stage.is_fresh(clip, cfg)

    second = cues_stage.run_cues(clip, cfg)
    assert second.cached and second.counts == first.counts

    moved = clip.model_copy(update={"zones": Zones(entry=None, lock=None)})
    assert not cues_stage.is_fresh(moved, cfg)
    assert not cues_stage.run_cues(moved, cfg).cached

    path = cues_stage.write_cue_plot(moved, cfg)
    assert path == paths.cue_plot_path(clip.id)
    with Image.open(path) as plot:
        assert plot.format == "PNG" and plot.width == 1400


def test_cues_need_perception(ingested, clip, cfg) -> None:
    changed = apply_overrides(cfg, {"perception.det_threshold": 0.6})
    with pytest.raises(StaleError, match=r"synthetic.*doorwatch perceive"):
        cues_stage.run_cues(clip, changed)
    paths.stage_meta_path(clip.id, cues_stage.Stage.PERCEPTION).unlink()
    with pytest.raises(StaleError, match="doorwatch perceive"):
        cues_stage.run_cues(clip, cfg)


def test_reasoning_dense(clip, dense, monkeypatch) -> None:
    cues_stage.run_cues(clip, dense)
    source = video.read_frames(paths.source_video_path(clip.id), range(N_FRAMES))
    seen: list[list[int]] = []
    build = reasoning_stage.build_images

    def spy(frames, persons, cfg):
        seen.append([next(i for i, s in enumerate(source) if (s == f).all()) for f in frames])
        return build(frames, persons, cfg)

    monkeypatch.setattr(reasoning_stage, "build_images", spy)
    summary, fake = _reason(
        clip, dense, Activity.LOITERING, Activity.UNCLEAR, Activity.WAITING, Activity.WAITING
    )
    decisions = reasoning_stage.load_decisions(clip.id)

    assert (summary.n_ticks, summary.n_model_calls, summary.n_no_person) == (6, 4, 2)
    assert summary.n_dropped == summary.n_invalid == summary.n_retried == 0
    assert summary.latency_median_s == summary.latency_max_s == LATENCY_S
    assert summary.activities == {
        Activity.LOITERING: 1,
        Activity.UNCLEAR: 1,
        Activity.WAITING: 2,
        Activity.NO_PERSON: 2,
    }
    model, rule = decisions[:4], decisions[4:]
    assert [d.visible_from_t for d in model] == [d.t_end + LATENCY_S for d in model]
    assert [d.risk for d in model] == [
        RiskLevel.SUSPICIOUS,
        RiskLevel.SUSPICIOUS,  # unclear keeps the previous risk
        RiskLevel.NORMAL,
        RiskLevel.NORMAL,
    ]
    for d in rule:
        assert (d.backend, d.model, d.attempts, d.triggered_by) == ("rule", "", 0, "none")
        assert d.frame_idxs == [] and d.latency_s == 0 and d.visible_from_t == d.t_end
        assert d.risk is RiskLevel.EMPTY
    assert len(fake.requests) == 4
    assert seen == [d.frame_idxs for d in model]
    for d, request in zip(model, fake.requests, strict=True):
        assert max(d.frame_idxs) <= math.floor(d.t_end * FPS)
        assert request.n_persons == 1 and len(request.images) == 1
    saved = sorted(p.name for p in paths.windows_dir(clip.id).iterdir())
    assert saved == ["w000.jpg", "w001.jpg", "w002.jpg", "w003.jpg"]
    assert (paths.windows_dir(clip.id) / "w000.jpg").read_bytes() == fake.requests[0].images[0]

    table = reasoning_stage.write_decision_table(clip, dense).read_text()
    rows = [line for line in table.splitlines() if line.startswith("| ")][
        2:
    ]  # without the header and its rule
    assert len(rows) == 6 and "a \\| b" in rows[0]

    again, unused = _reason(clip, dense)
    assert again.cached and unused.requests == []

    multi = apply_overrides(dense, {"reasoner.layout": "multi_image"})
    _reason(clip, multi)
    names = sorted(p.name for p in paths.windows_dir(clip.id).iterdir())
    assert "w000.jpg" not in names and "w000_1.jpg" in names


def test_reasoning_live_sim(clip, cfg) -> None:
    cues_stage.run_cues(clip, cfg)
    summary, fake = _reason(clip, cfg)
    decisions = reasoning_stage.load_decisions(clip.id)
    assert (summary.n_model_calls, summary.n_dropped, summary.n_no_person) == (2, 2, 2)
    assert [d.window_idx for d in decisions] == [0, 3, 4, 5]
    assert [d.dropped_before for d in decisions] == [0, 2, 0, 0]
    assert len(fake.requests) == 2
    table = reasoning_stage.write_decision_table(clip, cfg).read_text()
    assert sum("| dropped | track |" in line for line in table.splitlines()) == 2


def test_reasoning_prompt_and_variant(clip, cfg, tmp_path) -> None:
    with pytest.raises(StaleError, match="doorwatch cues"):
        _reason(clip, cfg)
    cues_stage.run_cues(clip, cfg)
    prompt = tmp_path / "prompt.md"
    prompt.write_text("{n_frames} {window_s} {cue_hints} {schema}")
    own = apply_overrides(cfg, {"reasoner.prompt_file": str(prompt)})
    _reason(clip, own)
    default = paths.stage_path(clip.id, reasoning_stage.Stage.REASONER).read_bytes()

    _reason(clip, own, Activity.LOITERING, variant="x")
    assert reasoning_stage.load_decisions(clip.id, "x")[0].output.activity is Activity.LOITERING
    assert paths.stage_path(clip.id, reasoning_stage.Stage.REASONER).read_bytes() == default
    assert (paths.windows_dir(clip.id, "x") / "w000.jpg").is_file()
    assert reasoning_stage.write_decision_table(clip, own, "x").name.endswith("__x.md")

    prompt.write_text("changed {n_frames} {window_s} {cue_hints} {schema}")
    summary, fake = _reason(clip, own)
    assert not summary.cached and fake.requests[0].prompt.startswith("changed")


def test_fusion(clip, dense) -> None:
    cues_stage.run_cues(clip, dense)
    with pytest.raises(StaleError, match="doorwatch reason"):
        fusion_stage.run_fusion(clip, dense)
    _reason(clip, dense, Activity.LOITERING)

    summary = fusion_stage.run_fusion(clip, dense)
    states = fusion_stage.load_states(clip.id)
    assert [s.frame_idx for s in states] == list(range(N_FRAMES))
    assert summary.max_state is max_state(states)
    assert sum(summary.state_frames.values()) == N_FRAMES
    assert summary.t_first_person == pytest.approx(0.4) and summary.t_alert is None
    assert summary.t_first_suspicious == next(s.t for s in states if s.state == "SUSPICIOUS")
    assert fusion_stage.run_fusion(clip, dense).cached

    other = apply_overrides(dense, {"reasoner.temperature": 0.5})
    _reason(clip, other)
    with pytest.raises(StaleError, match="doorwatch reason --clip synthetic"):
        fusion_stage.run_fusion(clip, dense)
    with pytest.raises(StaleError, match="--variant x"):
        fusion_stage.run_fusion(clip, dense, variant="x")


def test_record_holdout_run(cfg) -> None:
    for _ in range(2):
        reasoning_stage.record_holdout_run(["a"], cfg, command="doorwatch reason", variant=None)
    lines = paths.holdout_log_path().read_text().splitlines()
    assert len(lines) == 2
    entry = json.loads(lines[0])
    assert entry["clips"] == ["a"] and entry["variant"] is None
    assert entry["command"] == "doorwatch reason"
    assert {"timestamp", "git_sha", "config_hash"} <= entry.keys()
