import argparse
from typing import Sequence

from data.core.log import setup_logging
from data.fetchers.history import run_history
from data.fetchers.live import run_live
from data.scripts.fetch_today import run_today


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
    t_parser = subs.add_parser("today")

    _add_shared_args(t_parser)
    t_parser.add_argument("--hours", type=int, default=24)

    return parser


def _dispatch(args: argparse.Namespace) -> None:

    if args.command == "history":
        run_history(
            lat=args.lat,
            lon=args.lon,
            tz=args.tz,
            start=args.start,
            end=args.end,
            years=args.years,
        )

    elif args.command == "live":
        run_live(lat=args.lat, lon=args.lon, tz=args.tz)

    elif args.command == "today":
        run_today(lat=args.lat, lon=args.lon, tz=args.tz, hours=args.hours)

    else:
        raise ValueError(f"Unknown command: {args.command}")


def cli(argv: Sequence[str] | None = None) -> None:
    setup_logging()
    parser = build_parser()
    args = parser.parse_args(argv)
    _dispatch(args)
