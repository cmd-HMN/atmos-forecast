import argparse
import sys
from collections.abc import Sequence
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="model",
        description="Train, evaluate, benchmark, and select the champion forecasting model from the model registry.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to YAML configuration file (defaults to config.yaml or sample.config.yaml).",
    )
    parser.add_argument(
        "--family",
        type=str,
        default="baseline",
        help="Model family to run from registry (default: baseline; use 'all' for all families).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Specific registry keys to run (e.g. linear_v2_tab_scaled linear_v4_tab_scaled).",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Reload saved .pkl artifacts and run evaluation + sanity gates without retraining.",
    )
    parser.add_argument(
        "--download-data",
        action="store_true",
        help="Pull dataset/processed from Hopsworks before training/evaluation.",
    )
    parser.add_argument(
        "--push",
        action="store_true",
        help="Push saved models/<family>/ artifacts to Hopsworks.",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=("auto", "cpu", "cuda"),
        default=None,
        help="Torch device for deep models (overrides models.deep.device; default: cpu).",
    )
    parser.add_argument(
        "--cpu",
        dest="device",
        action="store_const",
        const="cpu",
        help="Force deep models onto CPU (overrides models.deep.device).",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Skip rendering PNG charts into assets/model/.",
    )
    parser.add_argument(
        "--no-readme",
        action="store_true",
        help="Skip generating model/README.md.",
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
    from model.runner import run_models

    try:
        run_models(
            family=args.family,
            model_keys=args.models,
            config_path=args.config,
            eval_only=args.eval_only,
            push=args.push,
            download_data=args.download_data,
            skip_plots=args.skip_plots,
            write_readme=not args.no_readme,
            use_rich=not args.norich,
            device=args.device,
        )
    except KeyboardInterrupt:
        sys.stderr.write("\nInterrupted by user.\n")
        raise SystemExit(130) from None
