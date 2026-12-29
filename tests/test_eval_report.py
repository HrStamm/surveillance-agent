"""The evaluation artifacts, from a synthetic clip."""

from PIL import Image

from doorwatch import paths
from doorwatch.eval import metrics, report
from doorwatch.io.manifest import Manifest
from doorwatch.reasoning.stage import record_holdout_run
from test_metrics import _entry, _run_stages, cfg  # noqa: F401
from test_stages import clip, dense, ingested  # noqa: F401


def test_write_all(clip, dense) -> None:  # noqa: F811
    _run_stages(clip, dense)
    for computed in (["x", "y"], [], None):
        record_holdout_run(["x", "y"], dense, command="c", variant="C", computed=computed)
    other = _entry(clip, split="holdout").model_copy(update={"id": "absent"})
    manifest = Manifest(clips=[_entry(clip), other])
    result = metrics.evaluate(manifest, dense, rows=["A", "C"])
    stale = paths.timeline_plot_path("absent")
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_bytes(b"old")

    written = report.write_all(result, manifest, dense)
    assert written == [
        paths.eval_json_path(),
        paths.results_md_path(),
        paths.timeline_plot_path(clip.id),
    ]
    assert not stale.exists()

    loaded = metrics.EvalReport.model_validate_json(paths.eval_json_path().read_text())
    assert loaded == result

    text = paths.results_md_path().read_text()
    assert "## Results per clip, dev" in text and "## Results per clip, holdout" in text
    assert "## Ablation" in text and "1 of 1 correct" in text
    assert "1 of 1 clip reached their expected state" in text
    assert "0 of 1 clip reached their expected state. Outcomes: 0 correct, 1 not run." in text
    assert "%" not in text
    runs = text.split("## Holdout runs")[1].strip().splitlines()[2:]
    assert [line.split(" | ")[-1] for line in runs] == ["x, y |", "none |", "- |"]

    with Image.open(written[-1]) as plot:
        assert plot.format == "PNG" and plot.width == 1400
