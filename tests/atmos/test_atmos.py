from __future__ import annotations

import pytest

import atmos
from atmos import data, eda, model, preprocess
from atmos.cli import build_parser, cli


def test_atmos_api__exposes_lazy_facades_and_public_functions() -> None:
    assert atmos.__version__ == "0.1.0"
    assert callable(data.history)
    assert callable(data.live)
    assert callable(data.pull_dataset)
    assert callable(data.push_dataset)
    assert callable(eda.run_eda)
    assert callable(eda.audit_physical_bounds)
    assert callable(preprocess.run_preprocessing)
    assert callable(preprocess.build_features)
    assert callable(model.run_models)
    assert hasattr(model.ModelRegistry, "register")
    assert callable(atmos.run_eda)
    assert callable(atmos.run_preprocessing)
    assert callable(atmos.run_models)


def test_atmos_api__unknown_attribute_raises_attribute_error() -> None:
    with pytest.raises(AttributeError):
        _ = eda.nonexistent_fn
    with pytest.raises(AttributeError):
        _ = atmos.nonexistent_top_level


def test_atmos_cli__help_and_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = build_parser()
    args = parser.parse_args(["eda", "--skip-plots", "--norich"])
    assert args.command == "eda"
    assert args.args == ["--skip-plots", "--norich"]

    cli(["--help"])
    out = capsys.readouterr().out
    assert "{data,eda,preprocess,model,agents}" in out

    forwarded: list[list[str]] = []
    monkeypatch.setattr(
        "eda.cli.parser.cli",
        lambda argv: forwarded.append(list(argv)),
    )
    cli(["eda", "--skip-plots", "--norich"])
    assert forwarded == [["--skip-plots", "--norich"]]


def test_atmos_cli__invalid_command_exits() -> None:
    with pytest.raises(SystemExit):
        cli(["invalid_cmd"])
