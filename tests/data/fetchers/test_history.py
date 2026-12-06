import copy
import logging

import pandas as pd
import pytest

from data.core.exceptions import DataValidationError
from data.fetchers.history import (
    _build_history_df,
    _validate_history_columns,
    _validate_history_payload,
    _warn_nan_share,
)
from data.scheme.schema import expected_columns


def test_build_history_df__valid_payloads__contains_every_expected_column(
    fake_weather_payload, fake_air_payload
):
    df = _build_history_df(
        fake_weather_payload, fake_air_payload, 31.55, 74.35, "Lahore"
    )
    for col in expected_columns("history"):
        assert col in df.columns
    assert "raining" in df.columns
    assert df["location"].iloc[0] == "Lahore"
    assert df["lat"].iloc[0] == 31.55
    assert df["lon"].iloc[0] == 74.35


@pytest.mark.parametrize(
    ("precip", "expected_flag"),
    [
        (0.0, 0),
        (0.09, 0),
        (0.1, 1),
        (5.0, 1),
    ],
    ids=["zero", "below_threshold", "exact_threshold", "heavy_rain"],
)
def test_build_history_df__raining_threshold__sets_correct_flag(
    fake_weather_payload, fake_air_payload, precip, expected_flag
):
    w = copy.deepcopy(fake_weather_payload)
    w["hourly"]["precipitation"] = [precip, precip]
    df = _build_history_df(w, fake_air_payload, 31.55, 74.35, "Lahore")
    assert df["raining"].iloc[0] == expected_flag


def test_validate_history_payload__mismatched_length__raises_validation_error(
    fake_weather_payload, fake_air_payload
):
    w = copy.deepcopy(fake_weather_payload)
    w["hourly"]["time"] = ["2024-01-01T00:00"]
    with pytest.raises(
        DataValidationError, match="Length mismatch between weather and air"
    ):
        _validate_history_payload(w, fake_air_payload)


def test_validate_history_columns__missing_column__raises_validation_error():
    incomplete_df = pd.DataFrame({"time": ["2024-01-01"], "temp": [20.0]})
    with pytest.raises(DataValidationError, match="Missing history columns"):
        _validate_history_columns(incomplete_df)


def test_warn_nan_share__columns_with_nan__logs_warning(caplog):
    df = pd.DataFrame({"temp": [20.0, None], "humidity": [50.0, 60.0]})
    with caplog.at_level(logging.WARNING):
        _warn_nan_share(df)
    assert "Column 'temp' NaN share: 50.00%" in caplog.text


def test_build_history_df__complete_payloads__no_hist_field_is_mostly_null(
    fake_weather_payload, fake_air_payload
):
    df = _build_history_df(
        fake_weather_payload, fake_air_payload, 31.55, 74.35, "Lahore"
    )
    for col in expected_columns("history"):
        assert float(df[col].isna().to_numpy().mean()) < 0.5


def test_build_history_df__time_column__uses_iso_with_passed_timezone(
    fake_weather_payload, fake_air_payload
):
    df = _build_history_df(
        fake_weather_payload,
        fake_air_payload,
        31.55,
        74.35,
        "Lahore",
        tz="Asia/Karachi",
    )
    assert df["time"].iloc[0].endswith(":00+05:00")
