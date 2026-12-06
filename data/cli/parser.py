import argparse
from collections.abc import Sequence
from typing import Any


def history(**kwargs: Any) -> Any:
    from data.fetchers.history import history as run_history

    return run_history(**kwargs)


def live(**kwargs: Any) -> Any:
    from data.fetchers.live import live as run_live

    return run_live(**kwargs)


def pull_dataset(**kwargs: Any) -> Any:
    from data.storage.hopsworks import pull_dataset as run_pull

    return run_pull(**kwargs)


def push_dataset(**kwargs: Any) -> Any:
    from data.storage.hopsworks import push_dataset as run_push

    return run_push(**kwargs)


def _add_norich_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--norich",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Disable Rich progress bar and formatted logs; print plain standard output only.",
    )


def _add_shared_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--lat", type=float, default=None)
    parser.add_argument("--lon", type=float, default=None)
    parser.add_argument("--tz", type=str, default=None)
    _add_norich_arg(parser)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="data",
        description="Fetch historical/live Open-Meteo datasets and sync with Hopsworks.",
    )
    parser.add_argument(
        "--norich",
        action="store_true",
        default=False,
        help="Disable Rich progress bar and formatted logs; print plain standard output only.",
    )
    subs = parser.add_subparsers(dest="command")
    h_parser = subs.add_parser("history", help="Fetch historical hourly archive.")
    _add_shared_args(h_parser)
    h_parser.add_argument("--start", type=str, default=None)
    h_parser.add_argument("--end", type=str, default=None)
    h_parser.add_argument("--years", type=int, default=None)
    l_parser = subs.add_parser("live", help="Fetch latest live hourly observation.")
    _add_shared_args(l_parser)
    g_parser = subs.add_parser(
        "pull", help="Download dataset files from Hopsworks into dataset/."
    )
    g_parser.add_argument("--subdir", action="append", default=None)
    _add_norich_arg(g_parser)
    p_parser = subs.add_parser("push", help="Upload local dataset files to Hopsworks.")
    p_parser.add_argument("--subdir", action="append", default=None)
    p_parser.add_argument("--all", action="store_true", dest="push_all")
    _add_norich_arg(p_parser)
    return parser


def _dispatch(args: argparse.Namespace) -> None:
    use_rich = not getattr(args, "norich", False)
    if args.command == "history":
        history(
            lat=args.lat,
            lon=args.lon,
            tz=args.tz,
            start=args.start,
            end=args.end,
            years=args.years,
            use_rich=use_rich,
        )
    elif args.command == "live":
        live(lat=args.lat, lon=args.lon, tz=args.tz, use_rich=use_rich)
    elif args.command == "pull":
        pull_dataset(subdirs=args.subdir, use_rich=use_rich)
    elif args.command == "push":
        subdirs = None if args.push_all else (args.subdir or ["raw", "live"])
        push_dataset(subdirs=subdirs, use_rich=use_rich)
    else:
        history(use_rich=use_rich)
        live(use_rich=use_rich)


def cli(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    from data.core.log import setup_logging

    setup_logging(use_rich=not getattr(args, "norich", False))
    _dispatch(args)
