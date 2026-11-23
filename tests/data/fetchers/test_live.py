import pytest

from data.core.exceptions import DataValidationError
from data.fetchers.live import (
    _build_live_record,
    _extract_live_value,
    _validate_live_columns,
    fetch_live,
)
from data.scheme.schema import expected_columns


def test_build_live_record__valid_payloads__contains_every_expected_column(
    fake_live_weather_payload, fake_live_air_payload
):
    rec = _build_live_record(
        fake_live_weather_payload,
        fake_live_air_payload,
        31.55,
        74.35,
        "Lahore",
    )
    for col in expected_columns("live"):
        assert col in rec
        assert rec[col] is not None
    assert rec["location"] == "Lahore"
    assert rec["lat"] == 31.55
    assert rec["lon"] == 74.35


def test_extract_live_value__missing_from_current__falls_back_to_hourly():
    w = {
        "current": {"time": 1700000000},
        "hourly": {"precipitation_probability": [42]},
    }
    a = {"current": {"time": 1700000000}}
    val = _extract_live_value(w, a, "precipitation_probability", "rain_prob")
    assert val == 42


def test_extract_live_value__null_rain__defaults_to_zero():
    w = {"current": {"rain": None}}
    a = {"current": {}}
    val = _extract_live_value(w, a, "rain", "rain_mm")
    assert val == 0.0


def test_validate_live_columns__missing_column__raises_validation_error():
    incomplete_rec = {"time": "2024-01-01T00:00:00", "temp": 20.0}
    with pytest.raises(DataValidationError, match="Missing live columns"):
        _validate_live_columns(incomplete_rec)


def test_fetch_live__valid_response__appends_to_live_csv_for_location(
    tmp_path, monkeypatch, fake_live_weather_payload, fake_live_air_payload
):
    out_file = tmp_path / "lahore_live.csv"

    def fake_get(url, params=None, timeout=15):
        if "air-quality" in url:
            return fake_live_air_payload
        return fake_live_weather_payload

    monkeypatch.setattr("data.fetchers.live._get", fake_get)
    monkeypatch.setattr("data.fetchers.live._reverse_name", lambda lat, lon: "Lahore")

    df = fetch_live(31.55, 74.35, "Asia/Karachi", out_path=out_file)
    assert out_file.exists()
    assert len(df) == 1
    assert df["location"].iloc[0] == "Lahore"


def test_build_live_record__local_timezone__matches_history_time_format(
    fake_live_weather_payload, fake_live_air_payload
):
    w = {
        **fake_live_weather_payload,
        "current": {**fake_live_weather_payload["current"], "time": 1700000000},
    }
    rec = _build_live_record(
        w,
        fake_live_air_payload,
        31.55,
        74.35,
        "Lahore",
        tz="Asia/Karachi",
    )
    # 1700000000 UTC is 2023-11-14T22:13:20Z -> 2023-11-15T03:13 in Asia/Karachi (UTC+5)
    assert rec["time"] == "2023-11-15T03:13"
