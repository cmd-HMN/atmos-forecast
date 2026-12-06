import argparse
from collections.abc import Sequence
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="preprocess",
        description="Run the preprocessing pipeline, save plots to assets/preprocess/, render preprocessing/README.md, and optionally push to Hopsworks.",
    )
    parser.add_argument(
        "--stage",
        choices=["all", "p1", "p2", "p3", "p4"],
        default="all",
        help="Pipeline stage to execute (default: all).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to YAML configuration file (defaults to config.yaml or sample.config.yaml).",
    )
    parser.add_argument(
        "--log-cols",
        nargs="+",
        default=None,
        help="Override columns receiving log1p transforms.",
    )
    parser.add_argument(
        "--skew-method",
        choices=["log1p", "yeojohnson", "both"],
        default=None,
        help="Skewness transform method: log1p (default), yeojohnson (train-fit), or both.",
    )
    parser.add_argument(
        "--fetch-live",
        action="store_true",
        help="Fetch the latest live observation via `data live` before ingestion.",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Skip rendering PNG plots into assets/preprocess/.",
    )
    parser.add_argument(
        "--no-readme",
        action="store_true",
        help="Skip generating preprocessing/README.md.",
    )
    parser.add_argument(
        "--push",
        action="store_true",
        help="Push dataset/raw and dataset/live to Hopsworks after preprocessing.",
    )
    parser.add_argument(
        "--push-all",
        action="store_true",
        help="When combined with --push, upload the entire dataset/ directory including processed/.",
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
    from preprocessing.runner import run_preprocessing

    run_preprocessing(
        stage=args.stage,
        config_path=args.config,
        log_cols=args.log_cols,
        skew_method=args.skew_method,
        fetch_live=args.fetch_live,
        skip_plots=args.skip_plots,
        write_readme=not args.no_readme,
        push=args.push,
        push_all=args.push_all,
        use_rich=not args.norich,
    )
