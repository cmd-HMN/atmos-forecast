from __future__ import annotations

import argparse
import importlib
import sys
from collections.abc import Sequence

_COMMAND_MODULES: dict[str, str] = {
    "data": "data.cli.parser",
    "eda": "eda.cli.parser",
    "preprocess": "preprocessing.cli.parser",
    "model": "model.cli.parser",
    "agents": "agents.cli.parser",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="atmos",
        description="Unified CLI for AgentWeather (atmos): data, eda, preprocess, model, and agents pipelines.",
    )
    parser.add_argument(
        "command",
        choices=list(_COMMAND_MODULES.keys()),
        help="Pipeline command to run: data, eda, preprocess, model, or agents.",
    )
    parser.add_argument(
        "args",
        nargs=argparse.REMAINDER,
        help="Arguments forwarded to the selected subcommand (use `atmos <command> --help`).",
    )
    return parser


def cli(argv: Sequence[str] | None = None) -> None:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    if not raw_args or raw_args[0] in ("-h", "--help"):
        build_parser().print_help()
        return

    cmd = raw_args[0]
    if cmd not in _COMMAND_MODULES:
        build_parser().error(
            f"invalid choice: {cmd!r} (choose from {', '.join(_COMMAND_MODULES)})"
        )

    mod = importlib.import_module(_COMMAND_MODULES[cmd])
    try:
        mod.cli(raw_args[1:])
    except KeyboardInterrupt:
        sys.stderr.write("\nInterrupted by user.\n")
        raise SystemExit(130) from None
