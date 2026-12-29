import pytest
import typer
from typer.testing import CliRunner

from doorwatch import cli, doctor

runner = CliRunner()


def test_help_lists_doctor() -> None:
    result = runner.invoke(cli.app, ["--help"])
    assert result.exit_code == 0
    assert "doctor" in result.output


@pytest.mark.parametrize(("status", "code"), [("ok", 0), ("warn", 0), ("error", 1)])
def test_doctor_exit_code(monkeypatch: pytest.MonkeyPatch, status: str, code: int) -> None:
    check = doctor.Check(name="x", status=status, detail="[not markup]")
    monkeypatch.setattr(doctor, "run_checks", lambda cfg: [check])
    result = runner.invoke(cli.app, ["doctor"])
    assert result.exit_code == code
    assert "[not markup]" in result.output


def test_parse_sets() -> None:
    sets = ["a.b=true", "c=0.5", "d=null", "e=x=y"]
    assert cli._parse_sets(sets) == {"a.b": True, "c": 0.5, "d": None, "e": "x=y"}
    with pytest.raises(typer.BadParameter):
        cli._parse_sets(["novalue"])


def test_load_cfg_applies_sets() -> None:
    assert cli._load_cfg(None, ["render.lang=en"]).render.lang == "en"
    with pytest.raises(typer.BadParameter):
        cli._load_cfg(None, ["no.such=1"])
