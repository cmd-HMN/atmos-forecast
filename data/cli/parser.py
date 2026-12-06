import argparse
from collections.abc import Sequence

from data.core.log import setup_logging
from data.fetchers.history import history
from data.fetchers.live import live
from data.storage.hopsworks import pull_dataset, push_dataset


def _add_shared_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--lat", type=float, default=None)
    parser.add_argument("--lon", type=float, default=None)
    parser.add_argument("--tz", type=str, default=None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="data")
    subs = parser.add_subparsers(dest="command")
    h_parser = subs.add_parser("history")
    _add_shared_args(h_parser)
    h_parser.add_argument("--start", type=str, default=None)
    h_parser.add_argument("--end", type=str, default=None)
    h_parser.add_argument("--years", type=int, default=None)
    l_parser = subs.add_parser("live")
    _add_shared_args(l_parser)
    g_parser = subs.add_parser(
        "pull", help="Download dataset files from Hopsworks into dataset/."
    )
    g_parser.add_argument("--subdir", action="append", default=None)
    p_parser = subs.add_parser("push", help="Upload local dataset files to Hopsworks.")
    p_parser.add_argument("--subdir", action="append", default=None)
    p_parser.add_argument("--all", action="store_true", dest="push_all")
    return parser


def _dispatch(args: argparse.Namespace) -> None:
    if args.command == "history":
        history(
            lat=args.lat,
            lon=args.lon,
            tz=args.tz,
            start=args.start,
            end=args.end,
            years=args.years,
        )
    elif args.command == "live":
        live(lat=args.lat, lon=args.lon, tz=args.tz)
    elif args.command == "pull":
        pull_dataset(subdirs=args.subdir)
    elif args.command == "push":
        subdirs = None if args.push_all else (args.subdir or ["raw", "live"])
        push_dataset(subdirs=subdirs)
    else:
        history()
        live()


def cli(argv: Sequence[str] | None = None) -> None:
    setup_logging()
    parser = build_parser()
    args = parser.parse_args(argv)
    _dispatch(args)
