"""The `doorwatch` command line. Thin: parses arguments and calls library code."""

import logging
import shlex
import sys
from collections.abc import Callable, Sequence
from enum import StrEnum
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer
import yaml
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table
from rich.text import Text

from doorwatch import paths
from doorwatch.config import (
    Config,
    apply_overrides,
    default_row_id,
    load_config,
    variant_config,
)
from doorwatch.io.manifest import (
    ClipSource,
    Manifest,
    holdout_ids,
    load_manifest,
    select_sources,
)

if TYPE_CHECKING:
    from doorwatch.reasoning.base import Reasoner
    from doorwatch.render.final_cut import FinalSummary

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    help="Watch short home-camera clips and draw what is happening on the picture.",
)

ConfigOption = Annotated[
    Path | None, typer.Option("--config", help="Config file (default: configs/default.yaml).")
]
SetOption = Annotated[
    list[str] | None,
    typer.Option("--set", metavar="KEY=VALUE", help="Override a dotted config key. Repeatable."),
]


class Split(StrEnum):
    DEV = "dev"
    HOLDOUT = "holdout"
    ALL = "all"


ClipOption = Annotated[
    list[str] | None,
    typer.Option("--clip", "-c", help="Clip id. Repeatable. Wins over --split."),
]
SplitOption = Annotated[Split, typer.Option("--split", help="Which clips to process.")]
ManifestOption = Annotated[
    Path | None, typer.Option("--manifest", help="Clip manifest (default: configs/clips.yaml).")
]
ForceOption = Annotated[bool, typer.Option("--force", help="Ignore the cache.")]
HoldoutOption = Annotated[
    bool, typer.Option("--holdout-run", help="Include the holdout clips (spec 2.1, rule 5).")
]
VariantOption = Annotated[
    str | None,
    typer.Option("--variant", help="Ablation row id, or any name for a separate cache namespace."),
]
# Spec 7.4: a clip below either of these is flagged by `probe`.
MIN_DURATION_S = 8.0
MIN_SHORT_SIDE_PX = 720


@app.callback()
def main(
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Debug logging.")] = False,
) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(message)s",
        handlers=[RichHandler(show_path=False)],
        force=True,
    )
    # The Ollama client logs every request at INFO through httpx.
    logging.getLogger("httpx").setLevel(logging.DEBUG if verbose else logging.WARNING)


def _parse_sets(sets: list[str] | None) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    for item in sets or []:
        key, separator, value = item.partition("=")
        if not separator or not key.strip():
            raise typer.BadParameter(f"expected key=value, got {item!r}", param_hint="--set")
        try:
            overrides[key.strip()] = yaml.safe_load(value)
        except yaml.YAMLError as exc:
            raise typer.BadParameter(f"bad value in {item!r}", param_hint="--set") from exc
    return overrides


def _load_cfg(config: Path | None, sets: list[str] | None) -> Config:
    overrides = _parse_sets(sets)
    try:
        return load_config(config, overrides)
    except (OSError, KeyError, ValueError, yaml.YAMLError) as exc:
        raise typer.BadParameter(f"could not load config: {exc}") from exc


@app.command()
def doctor(config: ConfigOption = None, sets: SetOption = None) -> None:
    """Check that the environment can run the pipeline."""
    from doorwatch.doctor import run_checks

    checks = run_checks(_load_cfg(config, sets))
    styles = {"ok": "green", "warn": "yellow", "error": "red"}
    table = Table("check", "status", "detail")
    for check in checks:
        # Text() keeps brackets in paths and error messages from being read as rich markup.
        table.add_row(check.name, Text(check.status, styles[check.status]), Text(check.detail))
    console = Console()
    console.print(table)
    errors = sum(check.status == "error" for check in checks)
    warnings = sum(check.status == "warn" for check in checks)
    console.print(f"{len(checks)} checks: {errors} errors, {warnings} warnings")
    if errors:
        raise typer.Exit(code=1)


def _load_clips(path: Path | None) -> Manifest:
    try:
        return load_manifest(path or paths.manifest_path())
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise typer.BadParameter(f"could not load manifest: {exc}") from exc


def _select(manifest: Manifest, clips: Sequence[str] | None, split: Split) -> list[ClipSource]:
    try:
        return select_sources(manifest, clip_ids=clips or None, split=split.value)
    except KeyError as exc:
        raise typer.BadParameter(f"unknown clip id: {exc.args[0]}", param_hint="--clip") from exc


def _guard_holdout(
    manifest: Manifest, sources: Sequence[ClipSource], holdout_run: bool
) -> list[ClipSource]:
    """Drop holdout clips unless this is a holdout run (spec 2.1, rule 5)."""
    if holdout_run:
        return list(sources)
    holdout = holdout_ids(manifest)
    skipped = [s.id for s in sources if s.id in holdout]
    if skipped:
        line = f"skipping holdout clips (use --holdout-run): {', '.join(skipped)}"
        Console().print(Text(line, "yellow"), soft_wrap=True)
    return [s for s in sources if s.id not in holdout]


def _table(*headers: str) -> Table:
    table = Table()
    for header in headers:
        table.add_column(header, overflow="fold")
    return table


@app.command()
def fetch(
    clips: ClipOption = None,
    split: SplitOption = Split.ALL,
    manifest: ManifestOption = None,
    config: ConfigOption = None,
    sets: SetOption = None,
) -> None:
    """Download the clips that have a download URL and no local file."""
    from doorwatch.io.fetch import fetch_all

    _load_cfg(config, sets)  # nothing to configure, but a bad config still fails early
    results = fetch_all(_select(_load_clips(manifest), clips, split))

    table = _table("clip", "status", "HTTP", "MB", "sha256")
    for r in results:
        table.add_row(
            Text(r.clip_id),
            r.status,
            "-" if r.http_status is None else str(r.http_status),
            "-" if r.n_bytes is None else f"{r.n_bytes / 1e6:.1f}",
            r.sha256 or "-",
        )
    console = Console()
    console.print(table)

    def line(text: str, style: str = "") -> None:
        console.print(Text(text, style), soft_wrap=True)  # unwrapped, so it can be pasted

    for r in results:
        if r.status in ("downloaded", "exists"):
            line(f"{r.clip_id}  sha256: {r.sha256}")
    missing = [r for r in results if r.status in ("no_url", "refused", "error")]
    if missing:
        line("MISSING FILES:", "bold yellow")
        for r in missing:
            line(f"  {r.clip_id}  {r.status}  {r.path}  {r.detail}".rstrip())
    mismatched = [r for r in results if r.status == "sha_mismatch"]
    for r in mismatched:
        line(f"SHA MISMATCH: {r.clip_id}  got {r.sha256}; {r.detail}", "bold red")
    if mismatched:
        raise typer.Exit(code=1)


@app.command()
def ingest(
    clips: ClipOption = None,
    split: SplitOption = Split.ALL,
    force: Annotated[bool, typer.Option("--force", help="Ignore the cache.")] = False,
    manifest: ManifestOption = None,
    config: ConfigOption = None,
    sets: SetOption = None,
) -> None:
    """Write the normalised copy of each clip that later stages read."""
    from doorwatch.io.ingest import is_cached, run_ingest

    cfg = _load_cfg(config, sets)
    table = _table("clip", "source", "fps", "normalised", "fps", "frames", "seconds", "result")
    skipped: list[str] = []
    for clip in _select(_load_clips(manifest), clips, split):
        try:
            cached = not force and is_cached(clip, cfg)
            record = run_ingest(clip, cfg, force=force)
        except FileNotFoundError as exc:
            skipped.append(str(exc))
            table.add_row(Text(clip.id), *["-"] * 6, Text("missing", "red"))
            continue
        src, out = record.source, record.video
        table.add_row(
            Text(clip.id),
            f"{src.width}x{src.height}",
            f"{src.fps:.2f}",
            f"{out.width}x{out.height}",
            f"{out.fps:.2f}",
            str(out.n_frames),
            f"{out.duration_s:.2f}",
            "cached" if cached else "new",
        )
    _print_with_skipped(table, skipped)


@app.command()
def probe(
    clips: ClipOption = None,
    split: SplitOption = Split.ALL,
    manifest: ManifestOption = None,
    config: ConfigOption = None,
    sets: SetOption = None,
) -> None:
    """Write the vetting sheets, ingesting first where needed."""
    from doorwatch.io.ingest import run_ingest
    from doorwatch.io.vetting import write_vetting

    cfg = _load_cfg(config, sets)
    table = _table("clip", "size", "fps", "frames", "seconds", "audio", "sheet", "note")
    skipped: list[str] = []
    for clip in _select(_load_clips(manifest), clips, split):
        try:
            record = run_ingest(clip, cfg)
        except FileNotFoundError as exc:
            skipped.append(str(exc))
            table.add_row(Text(clip.id), *["-"] * 6, Text("missing", "red"))
            continue
        sheet, _grid = write_vetting(clip.id, paths.source_video_path(clip.id))
        out = record.video
        notes = []
        if out.duration_s < MIN_DURATION_S:
            notes.append(f"under {MIN_DURATION_S:g} s")
        if min(out.width, out.height) < MIN_SHORT_SIDE_PX:
            notes.append(f"under {MIN_SHORT_SIDE_PX}p")
        table.add_row(
            Text(clip.id),
            f"{out.width}x{out.height}",
            f"{out.fps:.2f}",
            str(out.n_frames),
            f"{out.duration_s:.2f}",
            "yes" if record.source.has_audio else "no",
            Text(str(sheet)),
            Text(", ".join(notes), "yellow"),
        )
    _print_with_skipped(table, skipped)


def _relative(path: Path) -> str:
    """Relative to the repo root where possible, so output stays narrow."""
    root = paths.repo_root()
    return str(path.relative_to(root) if path.is_relative_to(root) else path)


def _px(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


@app.command()
def perceive(
    clips: ClipOption = None,
    split: SplitOption = Split.DEV,
    force: Annotated[bool, typer.Option("--force", help="Ignore the cache.")] = False,
    debug_video: Annotated[
        bool, typer.Option("--debug-video", help="Also write the debug video and sheet.")
    ] = False,
    benchmark: Annotated[
        bool,
        typer.Option("--benchmark", help="Time the devices on the first clip, then exit."),
    ] = False,
    manifest: ManifestOption = None,
    config: ConfigOption = None,
    sets: SetOption = None,
) -> None:
    """Find people and their poses in every frame."""
    from doorwatch.perception import stage

    cfg = _load_cfg(config, sets)
    sources = _select(_load_clips(manifest), clips, split)
    console = Console()
    if benchmark:
        if not sources:
            raise typer.BadParameter("no clip selected", param_hint="--clip")
        try:
            result = stage.benchmark_devices(sources[0], cfg)
        except FileNotFoundError as exc:
            console.print(Text(str(exc), "red"), soft_wrap=True)
            raise typer.Exit(code=1) from exc
        table = _table("device", "fps")
        for device, fps in result.fps.items():
            table.add_row(device, f"{fps:.1f}")
        console.print(table)
        console.print(
            f"median keypoint difference: {_px(result.median_kpt_diff_px)} px "
            f"over {result.n_compared} joints"
        )
        console.print(f"chosen device: {result.chosen}")
        console.print(Text(_relative(paths.device_benchmark_path())), soft_wrap=True)
        return

    # Short headers: the table has to fit 80 columns. Jitter is raw / smoothed, in pixels.
    table = _table("clip", "frames", "dev", "fps", "ids", "skeleton", "jitter px", "cached")
    skipped: list[str] = []
    written: list[Path] = []
    for clip in sources:
        try:
            summary = stage.run_perception(clip, cfg, force=force)
            if debug_video:
                written.append(stage.write_debug_video(clip, cfg))
                written.append(stage.write_debug_sheet(clip, cfg))
        except FileNotFoundError as exc:
            skipped.append(str(exc))
            table.add_row(Text(clip.id), *["-"] * 6, Text("missing", "red"))
            continue
        cached = "no"
        if summary.detection_cached:
            cached = "cached" if summary.tracking_cached else "detections"
        table.add_row(
            Text(clip.id),
            str(summary.n_frames),
            summary.device,
            f"{summary.infer_fps:.1f}",
            str(summary.n_tracks),
            f"{summary.frames_with_skeleton}/{summary.n_frames}",
            f"{_px(summary.jitter_raw_px)} / {_px(summary.jitter_smooth_px)}",
            cached,
        )
    console.print(table)
    for path in written:
        console.print(Text(_relative(path)), soft_wrap=True)
    for reason in skipped:
        console.print(Text(reason, "red"), soft_wrap=True)
    if skipped:
        raise typer.Exit(code=1)


def _load_variant(
    config: Path | None, sets: list[str] | None, variant: str | None
) -> tuple[Config, str | None]:
    """The config of a run and its cache namespace (None is the default one).

    A name that is an ablation row applies that row's overrides; any other name only separates
    the cache. `--set` is applied after the row.
    """
    cfg = _load_cfg(config, None)
    if variant in [row.id for row in cfg.ablation]:
        default = default_row_id(cfg)
        cfg = variant_config(cfg, variant)
        if variant == default:
            variant = None
    try:
        cfg = apply_overrides(cfg, _parse_sets(sets))
    except (KeyError, ValueError) as exc:
        raise typer.BadParameter(f"could not load config: {exc}", param_hint="--set") from exc
    return cfg, variant


def _seconds(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


@app.command()
def cues(
    clips: ClipOption = None,
    split: SplitOption = Split.DEV,
    force: ForceOption = False,
    plot: Annotated[bool, typer.Option("--plot", help="Also write the cue timeline plot.")] = False,
    manifest: ManifestOption = None,
    config: ConfigOption = None,
    sets: SetOption = None,
) -> None:
    """Compute pose and zone cues from the cached perception."""
    from doorwatch.cues import stage

    cfg = _load_cfg(config, sets)
    table = _table("clip", "events", "cues", "cached")
    skipped: list[str] = []
    written: list[Path] = []
    for clip in _select(_load_clips(manifest), clips, split):
        try:
            summary = stage.run_cues(clip, cfg, force=force)
            if plot:
                written.append(stage.write_cue_plot(clip, cfg))
        except (stage.StaleUpstreamError, FileNotFoundError) as exc:
            skipped.append(str(exc))
            table.add_row(Text(clip.id), "-", "-", Text("skipped", "red"))
            continue
        counts = ", ".join(f"{cue.value} {n}" for cue, n in summary.counts.items())
        table.add_row(
            Text(clip.id),
            str(summary.n_events),
            counts or "-",
            "cached" if summary.cached else "no",
        )
    console = Console()
    console.print(table)
    for path in written:
        console.print(Text(_relative(path)), soft_wrap=True)
    for reason in skipped:
        console.print(Text(reason, "red"), soft_wrap=True)
    if skipped:
        raise typer.Exit(code=1)


def _start_reasoner(
    manifest: Manifest, sources: Sequence[ClipSource], cfg: Config, variant: str | None
) -> "Reasoner":
    """A warmed-up reasoner, with the holdout marker written when holdout clips will be seen."""
    from doorwatch.reasoning import stage
    from doorwatch.reasoning.base import make_reasoner

    reasoner = make_reasoner(cfg.reasoner)
    reasoner.warm_up()
    if holdout_ids(manifest) & {s.id for s in sources}:
        stage.record_holdout_run(
            [s.id for s in sources],
            cfg,
            command=shlex.join(["doorwatch", *sys.argv[1:]]),
            variant=variant,
        )
    return reasoner


@app.command()
def reason(
    clips: ClipOption = None,
    split: SplitOption = Split.DEV,
    holdout_run: HoldoutOption = False,
    variant: VariantOption = None,
    force: ForceOption = False,
    smoke_test: Annotated[
        bool, typer.Option("--smoke-test", help="Only load the model and test it, then exit.")
    ] = False,
    manifest: ManifestOption = None,
    config: ConfigOption = None,
    sets: SetOption = None,
) -> None:
    """Ask the reasoner what is happening, one decision per window."""
    from doorwatch.reasoning import stage
    from doorwatch.reasoning.base import ReasonerError, make_reasoner

    cfg, variant = _load_variant(config, sets, variant)
    console = Console()

    def fail(exc: Exception) -> typer.Exit:
        console.print(Text(str(exc), "red"), soft_wrap=True)
        return typer.Exit(code=1)

    if smoke_test:
        try:
            reasoner = make_reasoner(cfg.reasoner)
            reasoner.warm_up()
        except ReasonerError as exc:
            raise fail(exc) from exc
        line = f"backend: {reasoner.backend}  model: {reasoner.model}  smoke test: ok"
        console.print(Text(line), soft_wrap=True)
        return

    clip_manifest = _load_clips(manifest)
    sources = _guard_holdout(clip_manifest, _select(clip_manifest, clips, split), holdout_run)
    if not sources:
        return
    table = _table(
        "clip", "model", "calls", "dropped", "rule", "invalid", "median / p90 s", "activities"
    )
    skipped: list[str] = []
    written: list[Path] = []
    try:
        reasoner = _start_reasoner(clip_manifest, sources, cfg, variant)
        for clip in sources:
            try:
                summary = stage.run_reasoning(
                    clip, cfg, variant=variant, force=force, reasoner=reasoner
                )
                written.append(stage.write_decision_table(clip, cfg, variant))
            except (stage.StaleUpstreamError, FileNotFoundError) as exc:
                skipped.append(str(exc))
                table.add_row(Text(clip.id), *["-"] * 6, Text("skipped", "red"))
                continue
            top = sorted(summary.activities.items(), key=lambda item: -item[1])[:3]
            table.add_row(
                Text(clip.id),
                Text(summary.model),
                str(summary.n_model_calls),
                str(summary.n_dropped),
                str(summary.n_no_person),
                str(summary.n_invalid),
                f"{_seconds(summary.latency_median_s)} / {_seconds(summary.latency_p90_s)}",
                ", ".join(f"{activity.value} {n}" for activity, n in top),
            )
    except ReasonerError as exc:
        raise fail(exc) from exc
    console.print(table)
    for path in written:
        console.print(Text(_relative(path)), soft_wrap=True)
    for message in skipped:
        console.print(Text(message, "red"), soft_wrap=True)
    if skipped:
        raise typer.Exit(code=1)


@app.command()
def fuse(
    clips: ClipOption = None,
    split: SplitOption = Split.DEV,
    holdout_run: HoldoutOption = False,
    variant: VariantOption = None,
    force: ForceOption = False,
    manifest: ManifestOption = None,
    config: ConfigOption = None,
    sets: SetOption = None,
) -> None:
    """Turn cached cues and decisions into one state per frame."""
    from doorwatch.fusion import stage

    cfg, variant = _load_variant(config, sets, variant)
    clip_manifest = _load_clips(manifest)
    sources = _guard_holdout(clip_manifest, _select(clip_manifest, clips, split), holdout_run)
    table = _table("clip", "max state", "first suspicious s", "alert s", "cached")
    skipped: list[str] = []
    for clip in sources:
        try:
            summary = stage.run_fusion(clip, cfg, variant=variant, force=force)
        except (stage.StaleUpstreamError, FileNotFoundError) as exc:
            skipped.append(str(exc))
            table.add_row(Text(clip.id), *["-"] * 3, Text("skipped", "red"))
            continue
        table.add_row(
            Text(clip.id),
            summary.max_state.value,
            _seconds(summary.t_first_suspicious),
            _seconds(summary.t_alert),
            "cached" if summary.cached else "no",
        )
    _print_with_skipped(table, skipped)


@app.command()
def render(
    clips: ClipOption = None,
    split: SplitOption = Split.DEV,
    variant: VariantOption = None,
    force: ForceOption = False,
    review: Annotated[
        bool, typer.Option("--review", help="Also write the review frames and sheet.")
    ] = False,
    manifest: ManifestOption = None,
    config: ConfigOption = None,
    sets: SetOption = None,
) -> None:
    """Draw the annotated video of each clip from its cached states."""
    from doorwatch.render import stage

    cfg, variant = _load_variant(config, sets, variant)
    # No holdout guard: drawing cached decisions is always allowed (spec 2.1, rule 5).
    headers = ["clip", "frames", "seconds", "video", "path"]
    table = _table(*headers, *(["review sheet"] if review else []))
    skipped: list[str] = []
    failed = False
    for clip in _select(_load_clips(manifest), clips, split):
        try:
            summary = stage.run_render(clip, cfg, variant=variant, force=force)
            check = stage.verify_video(summary.path)
            sheet = [stage.write_review_frames(clip, cfg, variant=variant).sheet] if review else []
        except (stage.StaleUpstreamError, FileNotFoundError) as exc:
            skipped.append(str(exc))
            blanks = ["-"] * (len(table.columns) - 2)
            table.add_row(Text(clip.id), *blanks, Text("skipped", "red"))
            continue
        failed = failed or not check.ok
        table.add_row(
            Text(clip.id),
            str(summary.n_frames),
            _seconds(summary.seconds),
            Text(check.describe(), "" if check.ok else "red"),
            Text(_relative(summary.path)),
            *(Text(_relative(path)) for path in sheet),
        )
    _print_with_skipped(table, skipped)
    if failed:
        raise typer.Exit(code=1)


@app.command("eval")
def evaluate_command(
    ablation: Annotated[
        bool, typer.Option("--ablation", help="Run and compare every ablation row.")
    ] = False,
    holdout_run: HoldoutOption = False,
    plots: Annotated[
        bool, typer.Option("--plots/--no-plots", help="Write the timeline plots.")
    ] = True,
    manifest: ManifestOption = None,
    config: ConfigOption = None,
    sets: SetOption = None,
) -> None:
    """Compare the cached states with what a human expects."""
    from doorwatch.eval import metrics, report

    if holdout_run and not ablation:
        raise typer.BadParameter(
            "holdout decisions are produced either by `doorwatch reason --holdout-run` "
            "or by `doorwatch eval --ablation --holdout-run`",
            param_hint="--holdout-run",
        )
    cfg = _load_cfg(config, sets)
    clip_manifest = _load_clips(manifest)
    notes: list[str] = []
    if ablation:
        notes = metrics.run_ablation(
            clip_manifest,
            cfg,
            holdout_run=holdout_run,
            command=shlex.join(["doorwatch", *sys.argv[1:]]),
        )
    rows = [row.id for row in cfg.ablation] if ablation else None
    result = metrics.evaluate(clip_manifest, cfg, rows=rows)
    result = result.model_copy(update={"notes": notes + result.notes})
    written = report.write_all(result, clip_manifest, cfg, plots=plots)

    default = report.default_row(result)
    table = _table(*report.CONSOLE_HEADERS)
    for cells in report.console_rows(default.clips):
        table.add_row(*map(Text, cells))
    console = Console()
    console.print(table)
    lines = [report.count_line(split, getattr(default, split)) for split in report.SPLITS]
    for line in [*lines, *result.notes, *(_relative(path) for path in written)]:
        console.print(Text(line), soft_wrap=True)
    if all(clip.outcome == "not_run" for row in result.rows for clip in row.clips):
        console.print(Text("nothing could be evaluated", "red"))
        raise typer.Exit(code=1)


def _print_final(summary: "FinalSummary") -> None:
    console = Console()

    def line(text: str, style: str = "") -> None:
        console.print(Text(text, style), soft_wrap=True)

    table = _table("clip", "tag", "frames", "shown", "whole clip", "alert s", "outcome")
    for s in summary.segments:
        table.add_row(
            Text(s.clip_id),
            Text(s.tag),
            str(s.n_frames),
            s.max_state_shown.value,
            s.max_state_whole_clip.value,
            _seconds(s.alert_t_shown),
            s.outcome,
        )
    console.print(table)
    line("end card:")
    for text in summary.end_card_lines:
        line(f"  {text}")
    line(
        f"clips {summary.clips}, alerts {summary.alerts}, false alarms {summary.false_alarms}, "
        f"matches eval: {'yes' if summary.matches_eval else 'NO'}"
    )
    line(
        f"{summary.duration_s:.2f} s, {summary.n_frames} frames, {summary.video.describe()}",
        "" if summary.video.ok else "red",
    )
    line(
        f"first frame: {summary.first_frame_persons} skeletons, "
        f"{summary.first_frame_provisional} provisional"
    )
    for warning in summary.warnings:
        line(f"warning: {warning}", "yellow")
    for path in (summary.output, summary.poster, *summary.stills, paths.final_json_path()):
        line(_relative(path))


@app.command()
def final(
    manifest: ManifestOption = None,
    config: ConfigOption = None,
    sets: SetOption = None,
    final_cut: Annotated[
        Path | None,
        typer.Option("--final-cut", help="Storyboard (default: configs/final_cut.yaml)."),
    ] = None,
    stills: Annotated[
        bool, typer.Option("--stills", help="Also write three stills to assets/img.")
    ] = False,
) -> None:
    """Cut the clips of the storyboard and the end card into the final video."""
    from doorwatch.render import final_cut as cut

    cfg = _load_cfg(config, sets)
    sources = {s.id: s for s in _select(_load_clips(manifest), None, Split.ALL)}
    try:
        summary = cut.build_final(
            cfg,
            cut.load_final_cut(final_cut),
            sources,
            stills_dir=paths.stills_dir() if stills else None,
        )
    except cut.FinalCutError as exc:
        Console().print(Text(str(exc), "red"), soft_wrap=True)
        raise typer.Exit(code=1) from exc
    _print_final(summary)
    if not summary.video.ok:
        raise typer.Exit(code=1)


def _step(stage: str, clip_id: str, work: Callable[[], str]) -> None:
    """Run one stage for one clip and print one line; the first failure ends the run."""
    console = Console()
    try:
        detail = work()
    except Exception as exc:  # whatever fails, say where and stop
        logging.getLogger(__name__).debug("%s failed", stage, exc_info=True)
        console.print(Text(f"{stage} {clip_id}: FAILED: {exc}", "red"), soft_wrap=True)
        raise typer.Exit(code=1) from exc
    console.print(Text(f"{stage} {clip_id}: {detail}"), soft_wrap=True)


def _done(cached: bool) -> str:
    return "cached" if cached else "done"


@app.command("all")
def run_all(
    manifest: ManifestOption = None,
    config: ConfigOption = None,
    sets: SetOption = None,
    holdout_run: HoldoutOption = False,
    force: ForceOption = False,
    skip_fetch: Annotated[
        bool, typer.Option("--skip-fetch", help="Do not download missing files.")
    ] = False,
    final_cut: Annotated[
        Path | None,
        typer.Option("--final-cut", help="Storyboard (default: configs/final_cut.yaml)."),
    ] = None,
) -> None:
    """Rebuild everything: every stage for each clip, then the evaluation and the final cut."""
    from doorwatch.cues import stage as cues_stage
    from doorwatch.eval import metrics, report
    from doorwatch.fusion import stage as fusion_stage
    from doorwatch.io import fetch as fetching
    from doorwatch.io import ingest as ingesting
    from doorwatch.perception import stage as perception_stage
    from doorwatch.reasoning import stage as reasoning_stage
    from doorwatch.render import final_cut as cut
    from doorwatch.render import stage as render_stage

    cfg = _load_cfg(config, sets)
    clip_manifest = _load_clips(manifest)
    every = _select(clip_manifest, None, Split.ALL)
    sources = _guard_holdout(clip_manifest, every, holdout_run)

    def fetch_step(clip: ClipSource) -> str:
        result = fetching.fetch_all([clip])[0]
        if result.status not in ("downloaded", "exists"):
            raise RuntimeError(f"{result.status} {result.path} {result.detail}".rstrip())
        return result.status

    def ingest_step(clip: ClipSource) -> str:
        cached = not force and ingesting.is_cached(clip, cfg)
        ingesting.run_ingest(clip, cfg, force=force)
        return _done(cached)

    def perceive_step(clip: ClipSource) -> str:
        summary = perception_stage.run_perception(clip, cfg, force=force)
        return f"{summary.n_frames} frames, {summary.n_tracks} tracks"

    def cues_step(clip: ClipSource) -> str:
        return _done(cues_stage.run_cues(clip, cfg, force=force).cached)

    reasoners: list[Reasoner] = []

    def reason_step(clip: ClipSource) -> str:
        if not reasoners:  # one warm-up for the run, and one holdout marker
            reasoners.append(_start_reasoner(clip_manifest, sources, cfg, None))
        summary = reasoning_stage.run_reasoning(clip, cfg, force=force, reasoner=reasoners[0])
        reasoning_stage.write_decision_table(clip, cfg, None)
        return f"{_done(summary.cached)}, {summary.n_model_calls} model calls"

    def fuse_step(clip: ClipSource) -> str:
        summary = fusion_stage.run_fusion(clip, cfg, force=force)
        return f"{_done(summary.cached)}, {summary.max_state.value}"

    def render_step(clip: ClipSource) -> str:
        summary = render_stage.run_render(clip, cfg, force=force)
        check = render_stage.verify_video(summary.path)
        if not check.ok:
            raise RuntimeError(f"video check: {check.describe()}")
        return f"{_done(summary.cached)}, {_relative(summary.path)}"

    steps: list[tuple[str, Callable[[ClipSource], str]]] = [
        *([] if skip_fetch else [("fetch", fetch_step)]),
        ("ingest", ingest_step),
        ("perceive", perceive_step),
        ("cues", cues_step),
        ("reason", reason_step),
        ("fuse", fuse_step),
        ("render", render_step),
    ]
    for name, work in steps:
        for clip in sources:
            _step(name, clip.id, partial(work, clip))

    def eval_step() -> str:
        result = metrics.evaluate(clip_manifest, cfg)
        written = report.write_all(result, clip_manifest, cfg)
        return _relative(written[0])

    _step("eval", "all clips", eval_step)

    storyboard: list[cut.FinalCutConfig] = []

    def load_step() -> str:
        storyboard.append(cut.load_final_cut(final_cut))
        return "storyboard loaded"

    _step("final", "storyboard", load_step)
    if any(segment.clip_id is None for segment in storyboard[0].segments):
        Console().print(Text("final: skipped, the storyboard has no clip ids"), soft_wrap=True)
        return

    def final_step() -> str:
        summary = cut.build_final(cfg, storyboard[0], {s.id: s for s in every})
        if not summary.video.ok:
            raise RuntimeError(f"video check: {summary.video.describe()}")
        for warning in summary.warnings:
            Console().print(Text(f"warning: {warning}", "yellow"), soft_wrap=True)
        return _relative(summary.output)

    _step("final", "video", final_step)


def _print_with_skipped(table: Table, skipped: Sequence[str]) -> None:
    """Print the table, then why clips were skipped; exit 1 if any was."""
    console = Console()
    console.print(table)
    for reason in skipped:
        console.print(Text(reason, "red"), soft_wrap=True)
    if skipped:
        raise typer.Exit(code=1)
