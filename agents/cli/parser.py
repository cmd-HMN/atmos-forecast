from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from agents.display import render_agent_summary
from agents.graph import run_agents


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="atmos agents",
        description="Run the 4-node LangGraph weather & AQI agent pipeline.",
    )
    parser.add_argument(
        "--trigger",
        choices=["hourly", "daily"],
        default="hourly",
        help="Run cadence: hourly (report only on new alerts) or daily (always generate report).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional path to config.yaml.",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Compatibility flag; alert and report generation are deterministic.",
    )
    parser.add_argument(
        "--push",
        action="store_true",
        help="Push updated dataset/ledger/ artifacts to Hopsworks.",
    )
    parser.add_argument(
        "--pull-ledger",
        action="store_true",
        help="Pull latest dataset/ledger/ from Hopsworks before running.",
    )
    parser.add_argument(
        "--retrain-on-drift",
        action="store_true",
        help="Trigger extra model training when live drift crosses threshold.",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=("auto", "cpu", "cuda"),
        default=None,
        help="Torch device for deep model retraining (overrides models.deep.device).",
    )
    parser.add_argument(
        "--cpu",
        dest="device",
        action="store_const",
        const="cpu",
        help="Force deep model retraining onto CPU (overrides models.deep.device).",
    )
    parser.add_argument(
        "--norich",
        action="store_true",
        help="Disable Rich progress bar and formatted summary output.",
    )
    parser.add_argument(
        "--noreport",
        action="store_true",
        help="Skip writing reports/*.md and latest_forecast.png; print report text only.",
    )
    return parser


def cli(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    use_rich = not args.norich
    state = run_agents(
        trigger=args.trigger,
        config_path=args.config,
        push=args.push,
        pull_ledger=args.pull_ledger,
        retrain_on_drift=args.retrain_on_drift,
        device=args.device,
        use_llm=not args.no_llm,
        use_rich=use_rich,
        write_report=not args.noreport,
    )
    render_agent_summary(state, trigger=args.trigger, use_rich=use_rich)
