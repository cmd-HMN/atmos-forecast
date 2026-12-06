import argparse
from collections.abc import Sequence
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eda",
        description="Run exploratory data analysis, save plots to assets/eda/, and render eda/README.md.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to YAML configuration file (defaults to config.yaml or sample.config.yaml).",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Path to raw hourly CSV directory (defaults to dataset/raw).",
    )
    parser.add_argument(
        "--cols",
        nargs="+",
        default=None,
        help="Optional subset of columns to focus spike, skew, and temporal reports on.",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Skip rendering PNG charts into assets/eda/.",
    )
    parser.add_argument(
        "--no-readme",
        action="store_true",
        help="Skip generating eda/README.md.",
    )
    parser.add_argument(
        "--norich",
        action="store_true",
        help="Disable Rich progress bar and formatted logs; print plain standard output only.",
    )
    return parser


def cli(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    from eda.runner import run_eda

    run_eda(
        config_path=args.config,
        raw_dir=args.raw_dir,
        cols=args.cols,
        skip_plots=args.skip_plots,
        write_readme=not args.no_readme,
        use_rich=not args.norich,
    )
