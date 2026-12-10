from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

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
        help="Disable Groq LLM calls and use deterministic fallbacks.",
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
    return parser


def cli(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    state = run_agents(
        trigger=args.trigger,
        config_path=args.config,
        push=args.push,
        pull_ledger=args.pull_ledger,
        retrain_on_drift=args.retrain_on_drift,
        use_llm=not args.no_llm,
    )
    alerts = len(state.get("hazards", []))
    drifts = len(state.get("drift_events", []))
    report = state.get("report_path") or "skipped"
    print(
        f"Agents run complete (trigger={args.trigger}, alerts={alerts}, "
        f"drift_events={drifts}, report={report})"
    )
