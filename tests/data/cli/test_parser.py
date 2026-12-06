import pytest

from data.cli.parser import _dispatch, build_parser


def test_build_parser__history_subcommand_flags__parsed_with_correct_types():
    parser = build_parser()
    args = parser.parse_args(
        [
            "history",
            "--lat",
            "31.55",
            "--lon",
            "74.35",
            "--tz",
            "Asia/Karachi",
            "--start",
            "2023-01-01",
            "--end",
            "2023-12-31",
            "--years",
            "2",
        ]
    )
    assert args.command == "history"
    assert args.lat == 31.55
    assert args.lon == 74.35
    assert args.tz == "Asia/Karachi"
    assert args.start == "2023-01-01"
    assert args.end == "2023-12-31"
    assert args.years == 2


def test_build_parser__live_subcommand_flags__parsed_with_correct_types():
    parser = build_parser()
    args = parser.parse_args(
        [
            "live",
            "--lat",
            "51.5",
            "--lon",
            "-0.12",
            "--tz",
            "Europe/London",
        ]
    )
    assert args.command == "live"
    assert args.lat == 51.5
    assert args.lon == -0.12
    assert args.tz == "Europe/London"


def test_build_parser__invalid_flag_value__exits_with_error():
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["history", "--lat", "not_a_float"])


def test_dispatch__no_subcommand__calls_both_history_and_live(monkeypatch):
    calls = []
    monkeypatch.setattr(
        "data.cli.parser.history", lambda **kwargs: calls.append("history")
    )
    monkeypatch.setattr("data.cli.parser.live", lambda **kwargs: calls.append("live"))
    parser = build_parser()
    args = parser.parse_args([])
    _dispatch(args)
    assert calls == ["history", "live"]


def test_dispatch__history_subcommand__calls_history_with_parsed_args(
    monkeypatch,
):
    called_with = {}

    def fake_history(**kwargs):
        called_with.update(kwargs)

    monkeypatch.setattr("data.cli.parser.history", fake_history)
    parser = build_parser()
    args = parser.parse_args(
        ["history", "--lat", "31.5", "--lon", "74.3", "--years", "1"]
    )
    _dispatch(args)
    assert called_with["lat"] == 31.5
    assert called_with["lon"] == 74.3
    assert called_with["years"] == 1


def test_dispatch__live_subcommand__calls_live_with_parsed_args(monkeypatch):
    called_with = {}

    def fake_live(**kwargs):
        called_with.update(kwargs)

    monkeypatch.setattr("data.cli.parser.live", fake_live)
    parser = build_parser()
    args = parser.parse_args(["live", "--lat", "12.3", "--lon", "45.6"])
    _dispatch(args)
    assert called_with["lat"] == 12.3
    assert called_with["lon"] == 45.6
    assert called_with["use_rich"] is True


def test_dispatch__norich_flag__passes_use_rich_false_to_subcommands(monkeypatch):
    calls: list[tuple[str, bool]] = []
    monkeypatch.setattr(
        "data.cli.parser.history",
        lambda **kw: calls.append(("history", kw["use_rich"])),
    )
    monkeypatch.setattr(
        "data.cli.parser.live", lambda **kw: calls.append(("live", kw["use_rich"]))
    )
    monkeypatch.setattr(
        "data.cli.parser.pull_dataset",
        lambda **kw: calls.append(("pull", kw["use_rich"])),
    )
    monkeypatch.setattr(
        "data.cli.parser.push_dataset",
        lambda **kw: calls.append(("push", kw["use_rich"])),
    )
    parser = build_parser()
    for argv in (
        ["--norich", "history"],
        ["live", "--norich"],
        ["pull", "--norich"],
        ["push", "--norich"],
    ):
        _dispatch(parser.parse_args(argv))
    assert calls == [
        ("history", False),
        ("live", False),
        ("pull", False),
        ("push", False),
    ]
