"""The evaluation artifacts the written report is built from. Counts, never shares of a hundred."""

from collections.abc import Sequence
from pathlib import Path
from statistics import median

from doorwatch import paths
from doorwatch.config import Config
from doorwatch.eval.metrics import ClipEval, Counts, EvalReport, RowEval, evaluate_clip
from doorwatch.io import cache
from doorwatch.io.ingest import load_ingest
from doorwatch.io.manifest import ClipEntry, Manifest
from doorwatch.reasoning import stage as reasoning_stage
from doorwatch.reasoning.scheduler import make_ticks
from doorwatch.schemas import State

SPLITS = ("dev", "holdout")
CLIP_HEADERS = [
    "clip", "expected", "reached", "outcome", "evident at s", "first SUSPICIOUS s", "ALERT s",
    "time to alert s", "calls", "dropped", "latency median / p90 s", "pose coverage",
    "eligible for final",
]  # fmt: skip
# The columns that fit a terminal; `results.md` has all of them.
CONSOLE_HEADERS = ["clip", "expected", "reached", "outcome", "ALERT s", "time to alert s"]
_OTHER_OUTCOMES = ("missed", "false_alarm", "over_escalation", "under_escalation", "not_run")


def _num(value: float | None, digits: int = 2) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _words(name: str) -> str:
    return name.replace("_", " ")


def _latency(clip: ClipEval) -> str:
    return f"{_num(clip.latency_median_s)} / {_num(clip.latency_p90_s)}"


def default_row(report: EvalReport) -> RowEval:
    return next(row for row in report.rows if row.row_id == report.default_row)


def clip_rows(clips: Sequence[ClipEval]) -> list[list[str]]:
    """One line of cells per clip, in the order of `CLIP_HEADERS`."""
    return [
        [
            c.clip_id,
            c.expected_max_state.value,
            c.reached_max_state.value if c.reached_max_state else "-",
            _words(c.outcome),
            _num(c.evident_at_s, 1),
            _num(c.t_first_suspicious),
            _num(c.t_alert),
            _num(c.time_to_alert_s),
            "-" if c.n_reasoner_calls is None else str(c.n_reasoner_calls),
            "-" if c.n_dropped is None else str(c.n_dropped),
            _latency(c),
            _num(c.pose_coverage),
            "yes" if c.eligible_for_final else "no",
        ]
        for c in clips
    ]


def console_rows(clips: Sequence[ClipEval]) -> list[list[str]]:
    wanted = [CLIP_HEADERS.index(header) for header in CONSOLE_HEADERS]
    return [[row[i] for i in wanted] for row in clip_rows(clips)]


def _others(counts: Counts) -> str:
    return ", ".join(
        f"{getattr(counts, name)} {_words(name)}"
        for name in _OTHER_OUTCOMES
        if getattr(counts, name)
    )


def count_line(split: str, counts: Counts) -> str:
    """The counts of one split in words."""
    noun = "clip" if counts.n == 1 else "clips"
    line = f"{split}: {counts.correct} of {counts.n} {noun} reached their expected state"
    others = _others(counts)
    breakdown = ", ".join(filter(None, [f"{counts.correct} correct", others]))
    return f"{line}. Outcomes: {breakdown}."


def _computed(clips: list[str] | None) -> str:
    """The clips a holdout run really computed; `-` when the log does not say."""
    if clips is None:
        return "-"
    return ", ".join(clips) or "none"


def _ensure_parent(path: Path) -> Path:
    paths.ensure_dir(path.parent)
    return path


def write_eval_json(report: EvalReport) -> Path:
    path = paths.eval_json_path()
    cache.write_json(path, report)
    return path


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    def line(cells: Sequence[str]) -> str:
        return "| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |"

    return [line(headers), "|" + " --- |" * len(headers), *map(line, rows)]


def _ablation_cell(counts: Counts) -> str:
    return ", ".join(filter(None, [f"{counts.correct} of {counts.n} correct", _others(counts)]))


def _matrix_cell(clip: ClipEval) -> str:
    if clip.reached_max_state is None:
        return "not run"
    mark = "" if clip.reached_max_state == clip.expected_max_state else " ✗"
    return f"{clip.reached_max_state.value}{mark}"


def write_results_md(report: EvalReport) -> Path:
    default = default_row(report)
    lines = [
        "# Evaluation results",
        "",
        f"Created {report.created_at}, git {report.git_sha}. "
        f"A skeleton needs {report.skeleton_min_joints} joints at confidence "
        f"{report.min_keypoint_conf} or above.",
    ]
    for split in SPLITS:
        clips = [c for c in default.clips if c.split == split]
        lines += ["", f"## Results per clip, {split} (row {default.row_id})", ""]
        lines += _md_table(CLIP_HEADERS, clip_rows(clips))
    lines += ["", "## Counts"]
    for split in SPLITS:
        lines += ["", count_line(split, getattr(default, split))]

    ablation = []
    for row in report.rows:
        latencies = [value for c in row.clips for value in c.latencies_s]
        ablation.append(
            [
                row.row_id,
                row.label,
                _ablation_cell(row.dev),
                _ablation_cell(row.holdout),
                _num(median(latencies) if latencies else None),
            ]
        )
    lines += ["", "## Ablation", ""]
    lines += _md_table(["row", "configuration", "dev", "holdout", "latency median s"], ablation)

    lines += ["", "## Reached state per clip and row", "", "✗ differs from the expected state.", ""]
    matrix = [
        [
            clip.clip_id,
            clip.split,
            clip.expected_max_state.value,
            *(_matrix_cell(row.clips[i]) for row in report.rows),
        ]
        for i, clip in enumerate(default.clips)
    ]
    lines += _md_table(["clip", "split", "expected", *(r.row_id for r in report.rows)], matrix)

    lines += ["", f"## Timings (row {default.row_id})", ""]
    timings = [
        [
            c.clip_id,
            _num(c.perception_fps, 1),
            "-" if c.n_reasoner_calls is None else str(c.n_reasoner_calls),
            "-" if c.n_dropped is None else str(c.n_dropped),
            _latency(c),
        ]
        for c in default.clips
    ]
    headers = ["clip", "perception fps", "calls", "dropped", "latency median / p90 s"]
    lines += _md_table(headers, timings)

    lines += ["", "## Holdout runs", ""]
    if report.holdout_runs:
        keys = ["timestamp", "git_sha", "config_hash", "variant"]
        runs = [
            [
                *(str(run.get(k) or "-") for k in keys),
                ", ".join(run.get("clips", [])),
                _computed(run.get("computed")),
            ]
            for run in report.holdout_runs
        ]
        lines += _md_table(
            ["timestamp", "git SHA", "config hash", "variant", "clips", "computed"], runs
        )
    else:
        lines.append("No holdout run has been recorded.")

    path = _ensure_parent(paths.results_md_path())
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def plot_timeline(entry: ClipEntry, cfg: Config, *, variant: str | None = None) -> Path:
    """The whole clip at once: an evaluation figure, never rendered into the video."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    from doorwatch.fusion.stage import load_states
    from doorwatch.render.theme import state_color

    def color(state: State) -> tuple[float, ...]:
        return tuple(channel / 255 for channel in state_color(state, False))

    clip = evaluate_clip(entry, cfg, variant=variant)
    states = load_states(entry.id, variant)
    decisions = reasoning_stage.load_decisions(entry.id, variant)
    record = load_ingest(entry.id)
    duration = record.video.duration_s
    decided = {d.window_idx for d in decisions}
    ticks = make_ticks(duration, cfg.reasoner.window_s, cfg.reasoner.stride_s)
    dropped = [tick.t_end for tick in ticks if tick.idx not in decided]

    figure, axes = plt.subplots(figsize=(14, 4))
    try:
        start = 0
        for i in range(1, len(states) + 1):
            if i == len(states) or states[i].state != states[start].state:
                end = duration if i == len(states) else states[i].t
                axes.axvspan(states[start].t, end, 0.0, 0.25, color=color(states[start].state))
                start = i
        for d in decisions:
            axes.plot([d.t_end, d.visible_from_t], [1.6, 1.6], color="0.6", linewidth=0.8)
            axes.plot([d.t_end], [1.6], marker="o", color="0.2", markersize=4)
            axes.text(
                d.t_end,
                1.75,
                d.output.activity.value,
                rotation=45,
                ha="left",
                va="bottom",
                fontsize=7,
            )
        if dropped:
            axes.plot(
                dropped, [1.3] * len(dropped), "x", color="0.4", markersize=5, label="dropped"
            )
        if clip.evident_at_s is not None:
            axes.axvline(clip.evident_at_s, color="black", linestyle="--", label="evident")
        if clip.t_alert is not None:
            axes.axvline(clip.t_alert, color=color(State.ALERT), label="alert")
        for state in State:
            axes.plot([], [], color=color(state), linewidth=6, label=state.value)
        axes.set_xlim(0.0, max([duration, *(d.visible_from_t for d in decisions)]))
        axes.set_ylim(0.0, 4.0)
        axes.set_yticks([])
        axes.set_xlabel("clip time, s")
        axes.set_title(f"{entry.id}" + (f" ({variant})" if variant else ""))
        axes.legend(loc="upper right", ncols=4, fontsize=7)
        path = _ensure_parent(paths.timeline_plot_path(entry.id, variant))
        figure.tight_layout()
        figure.savefig(path, dpi=100)
    finally:
        plt.close(figure)
    return path


def write_all(
    report: EvalReport, manifest: Manifest, cfg: Config, *, plots: bool = True
) -> list[Path]:
    """`eval.json`, `results.md` and a timeline plot per evaluated clip of the default row."""
    written = [write_eval_json(report), write_results_md(report)]
    if not plots:
        return written
    for clip in default_row(report).clips:
        if clip.outcome == "not_run":
            # A plot of an older configuration would contradict the tables.
            paths.timeline_plot_path(clip.clip_id).unlink(missing_ok=True)
        else:
            written.append(plot_timeline(manifest.get(clip.clip_id), cfg))
    return written
