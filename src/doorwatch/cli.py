"""The `doorwatch` command line. Thin: parses arguments and calls library code."""

import logging
from pathlib import Path
from typing import Annotated, Any

import typer
import yaml
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table
from rich.text import Text

from doorwatch.config import Config, load_config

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
