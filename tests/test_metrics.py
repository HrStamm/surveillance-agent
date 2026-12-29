"""Evaluation on synthetic clips: no model, no footage."""

import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from doorwatch import paths
from doorwatch.config import Config, apply_overrides, load_config
from doorwatch.cues import stage as cues_stage
from doorwatch.eval import metrics
from doorwatch.fusion import stage as fusion_stage
from doorwatch.io.ingest import run_ingest
from doorwatch.io.manifest import ClipEntry, ClipSource, Manifest
from doorwatch.perception import stage as perception_stage
from doorwatch.perception.base import PoseResult
from doorwatch.reasoning import stage as reasoning_stage
from doorwatch.reasoning.base import ReasonerError
from doorwatch.schemas import Activity, FramePerception, State
from test_stages import FakeBackend, FakeClock, FakeReasoner, clip, dense, ingested  # noqa: F401

_REACHED = [State.IDLE, State.NORMAL, State.SUSPICIOUS, State.ALERT]
_ROWS = [
    {"id": "A", "label": "Rules only", "set": {"reasoner.backend": "rules"}},
    {"id": "B", "label": "No cue hints", "set": {"reasoner.pass_cue_hints": False}},
    {"id": "C", "label": "Default", "set": {}},
]


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    """Own rows, model name and prompt file: editing `default.yaml` must not break a test."""
    prompt = tmp_path / "prompt.md"
    prompt.write_text("{n_frames} {window_s} {cue_hints} {schema}")
    data = load_config().model_dump()
    data["reasoner"] |= {"backend": "ollama", "model": "test-model", "prompt_file": str(prompt)}
    data["ablation"] = _ROWS
    return Config.model_validate(data)


@pytest.mark.parametrize(
    ("expected", "outcomes"),
    [
        (State.NORMAL, ["under_escalation", "correct", "over_escalation", "false_alarm"]),
        (State.SUSPICIOUS, ["under_escalation", "under_escalation", "correct", "over_escalation"]),
        (State.ALERT, ["missed", "missed", "missed", "correct"]),
    ],
)
def test_classify(expected: State, outcomes: list[str]) -> None:
    assert [metrics.classify(expected, reached) for reached in _REACHED] == outcomes


def test_pose_coverage(make_person, standing_kpts) -> None:
    person = make_person(0, standing_kpts(100, 170, 120))
    frames = [
        FramePerception(frame_idx=i, t=float(i), persons=[person] if i < 2 else [], motion_score=0)
        for i in range(4)
    ]
    assert metrics.pose_coverage(frames, None, 0.5, 8) == 0.5
    assert metrics.pose_coverage(frames, [(1.0, 2.0)], 0.5, 8) == 0.5
    assert metrics.pose_coverage(frames, [(0.0, 1.0)], 0.5, 8) == 1.0
    assert metrics.pose_coverage(frames, [(10.0, 11.0)], 0.5, 8) is None
    assert metrics.pose_coverage(frames, [], 0.5, 8) is None
    assert metrics.pose_coverage(frames, None, 0.95, 8) == 0.0


def _entry(
    source: ClipSource,
    split: str = "dev",
    max_state: str = "SUSPICIOUS",
    evident_at_s: float | None = 2.0,
) -> ClipEntry:
    data = source.model_dump()
    return ClipEntry.model_validate(
        {
            "id": data["id"],
            "file": data["file"],
            "source": {
                k: data[k] for k in ("page", "download", "licence", "licence_checked", "sha256")
            }
            | {"publish_ok": True},
            "staged": data["staged"],
            "camera": data["camera"],
            "baked_overlay": data["baked_overlay"],
            "use_range_s": data["use_range_s"],
            "zones": data["zones"],
            "split": split,
            "expected": {
                "max_state": max_state,
                "evident_at_s": evident_at_s,
                "labelled_by": "test",
            },
        }
    )


def _run_stages(source: ClipSource, cfg) -> None:
    cues_stage.run_cues(source, cfg)
    clock = FakeClock()
    fake = FakeReasoner(clock, [Activity.LOITERING])
    reasoning_stage.run_reasoning(source, cfg, reasoner=fake, clock=clock)
    fusion_stage.run_fusion(source, cfg)


def test_evaluate_clip(clip, dense) -> None:  # noqa: F811
    entry = _entry(clip)
    before = metrics.evaluate_clip(entry, dense, variant=None)
    assert before.outcome == "not_run" and before.reached_max_state is None
    assert before.n_reasoner_calls is None and before.pose_coverage == pytest.approx(44 / 60)

    _run_stages(clip, dense)
    result = metrics.evaluate_clip(entry, dense, variant=None)
    assert result.outcome == "correct" and result.reached_max_state is State.SUSPICIOUS
    assert result.t_alert is None and result.time_to_alert_s is None
    assert result.time_to_suspicious_s == pytest.approx(result.t_first_suspicious - 2.0)
    assert (result.n_ticks, result.n_reasoner_calls, result.n_no_person) == (6, 4, 2)
    assert result.latencies_s == [2.5] * 4 and result.latency_median_s == 2.5
    assert result.eligible_for_final and result.duration_s == pytest.approx(6.0)
    late = metrics.evaluate_clip(_entry(clip, evident_at_s=None), dense, variant=None)
    assert late.time_to_suspicious_s is None
    assert metrics.evaluate_clip(entry, dense, variant="A").outcome == "not_run"

    changed = apply_overrides(dense, {"reasoner.temperature": 0.5})
    assert metrics.evaluate_clip(entry, changed, variant=None).outcome == "not_run"


@pytest.mark.parametrize("evident", [0.5, 5.9])
def test_time_to_alert(clip, dense, monkeypatch, evident: float) -> None:  # noqa: F811
    _run_stages(clip, dense)
    load = fusion_stage.load_summary

    def alerted(clip_id, variant=None):
        return load(clip_id, variant).model_copy(update={"max_state": State.ALERT, "t_alert": 3.0})

    monkeypatch.setattr(fusion_stage, "load_summary", alerted)
    entry = _entry(clip, max_state="ALERT", evident_at_s=evident)
    result = metrics.evaluate_clip(entry, dense, variant=None)
    assert result.outcome == "correct"
    assert result.time_to_alert_s == pytest.approx(3.0 - evident)  # negative when early


def test_count(clip, dense) -> None:  # noqa: F811
    base = metrics.evaluate_clip(_entry(clip), dense, variant=None)
    missed = base.model_copy(update={"outcome": "missed", "expected_max_state": State.ALERT})
    counts = metrics.count([base, missed])
    assert (counts.n, counts.not_run, counts.missed, counts.correct) == (2, 1, 1, 0)
    assert (counts.n_expected_alert, counts.n_expected_suspicious) == (1, 1)


@pytest.fixture
def four_clips(clip, dense, standing_kpts) -> Manifest:  # noqa: F811
    """Two dev and two holdout clips, perceived and with cues."""
    kpts = standing_kpts(160, 170, 140)
    person = PoseResult.create(
        [[120, 30, 200, 175]],
        [0.9],
        [[(x, y) for x, y, _ in kpts]],
        [[c for *_, c in kpts]],
    )
    entries = []
    for name, split in (("d1", "dev"), ("d2", "dev"), ("h1", "holdout"), ("h2", "holdout")):
        source = clip.model_copy(update={"id": name})
        run_ingest(source, dense)
        perception_stage.run_perception(source, dense, backend=FakeBackend(person))
        cues_stage.run_cues(source, dense)
        entries.append(_entry(source, split=split))
    return Manifest(clips=entries)


class _Factory:
    def __init__(self, broken: str | None = None) -> None:
        self.broken = broken
        self.built: list[FakeReasoner] = []

    def __call__(self, cfg) -> FakeReasoner:
        if cfg.backend == self.broken:
            raise ReasonerError("not available")
        fake = FakeReasoner(FakeClock(), [Activity.WAITING])
        self.built.append(fake)
        return fake

    @property
    def calls(self) -> int:
        return sum(len(f.requests) for f in self.built)


def _has_states(clip_id: str, variant: str | None = None) -> bool:
    return paths.stage_path(clip_id, cues_stage.Stage.FUSION, variant=variant).is_file()


def _logged() -> Sequence[str]:
    path = paths.holdout_log_path()
    return path.read_text().splitlines() if path.is_file() else []


def test_run_ablation(four_clips, dense) -> None:  # noqa: F811
    factory = _Factory()
    notes = metrics.run_ablation(four_clips, dense, holdout_run=False, reasoner_factory=factory)
    assert notes == [] and len(factory.built) == 3
    for variant in (None, "A", "B"):
        assert _has_states("d1", variant) and _has_states("d2", variant)
        assert not _has_states("h1", variant) and not _has_states("h2", variant)
    assert not _has_states("d1", "C")  # the default row has the default namespace
    assert _logged() == []
    assert paths.decision_table_path("d1", "A").is_file()

    metrics.run_ablation(four_clips, dense, holdout_run=True, reasoner_factory=factory)
    lines = [json.loads(line) for line in _logged()]
    assert [(r["variant"], r["computed"]) for r in lines] == [(row, ["h1", "h2"]) for row in "ABC"]
    assert all(_has_states("h1", v) and _has_states("h2", v) for v in (None, "A", "B"))

    again = _Factory()
    assert metrics.run_ablation(four_clips, dense, holdout_run=True, reasoner_factory=again) == []
    assert again.built == [] and again.calls == 0
    assert [json.loads(line)["computed"] for line in _logged()[3:]] == [[], [], []]

    report = metrics.evaluate(four_clips, dense, rows=["A", "B", "C"])
    assert [r.variant for r in report.rows] == ["A", "B", None]
    assert all(r.dev.n == r.holdout.n == 2 and r.dev.not_run == 0 for r in report.rows)
    assert len(report.holdout_runs) == 6 and report.holdout_runs[0]["variant"] == "A"


def test_run_ablation_notes_failures(four_clips, dense) -> None:  # noqa: F811
    paths.stage_meta_path("d2", cues_stage.Stage.CUES).unlink()
    factory = _Factory(broken="rules")  # row A
    notes = metrics.run_ablation(four_clips, dense, holdout_run=False, reasoner_factory=factory)
    assert any(n.startswith("row A: stopped: not available") for n in notes)
    assert sum("d2" in n for n in notes) == 3
    assert not _has_states("d1", "A")
    assert _has_states("d1", "B") and _has_states("d1")


def test_holdout_log_survives_a_failure(four_clips, dense) -> None:  # noqa: F811
    class Dies(FakeReasoner):
        def decide(self, request):
            if paths.stage_path("h1", cues_stage.Stage.FUSION).is_file():
                raise ReasonerError("gone")
            return super().decide(request)

    def factory(cfg):
        return Dies(FakeClock(), [Activity.WAITING])

    only_default = dense.model_copy(update={"ablation": dense.ablation[2:]})
    notes = metrics.run_ablation(
        four_clips, only_default, holdout_run=True, reasoner_factory=factory
    )
    assert notes == ["row C: stopped: gone"]
    [line] = _logged()
    assert json.loads(line)["computed"] == ["h1"]
