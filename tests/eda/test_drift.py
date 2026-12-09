from __future__ import annotations

import numpy as np
import polars as pl

from atmos import eda as atmos_eda
from eda.analysis.relationships import check_data_drift, check_model_drift


def test_check_data_drift_detects_shift_and_stable_columns() -> None:
    rng = np.random.default_rng(7)
    ref_df = pl.DataFrame(
        {
            "aqi": rng.normal(100.0, 10.0, 200),
            "temp": rng.normal(25.0, 2.0, 200),
        }
    )
    cur_df = pl.DataFrame(
        {
            "aqi": rng.normal(180.0, 10.0, 120),
            "temp": rng.normal(25.1, 2.0, 120),
        }
    )

    result = check_data_drift(ref_df, cur_df, cols=["aqi", "temp"], psi_threshold=0.2)
    assert result["drifted"] is True
    assert "aqi" in result["drifted_columns"]
    assert "temp" not in result["drifted_columns"]
    by_col = {row["column"]: row for row in result["rows"]}
    assert by_col["aqi"]["status"] == "DRIFT"
    assert by_col["temp"]["status"] == "OK"


def test_check_model_drift_compares_matured_forecasts_to_actuals() -> None:
    actuals_df = pl.DataFrame(
        {
            "time": ["2026-12-08T12:00:00Z", "2026-12-08T13:00:00Z"],
            "aqi": [100.0, 110.0],
            "temp": [24.0, 25.0],
            "rain_mm": [0.0, 2.5],
        }
    )
    matured = [
        {
            "forecast_time_utc": "2026-12-08T12:00:00Z",
            "metric": "y_aqi",
            "forecast": 140.0,
        },
        {
            "forecast_time_utc": "2026-12-08T13:00:00Z",
            "metric": "y_aqi",
            "forecast": 150.0,
        },
        {
            "forecast_time_utc": "2026-12-08T12:00:00Z",
            "metric": "y_temp",
            "forecast": 24.5,
        },
        {
            "forecast_time_utc": "2026-12-08T13:00:00Z",
            "metric": "y_raining",
            "forecast": 1.0,
        },
    ]
    baseline_rmse = {"y_aqi": 20.0, "y_temp": 1.8, "y_raining": 0.3}

    result = check_model_drift(
        matured_forecasts=matured,
        actuals_df=actuals_df,
        baseline_rmse=baseline_rmse,
        ratio_threshold=1.35,
    )
    assert result["drifted"] is True
    assert result["drifted_metrics"] == ["y_aqi"]
    by_metric = {row["metric"]: row for row in result["rows"]}
    assert by_metric["y_aqi"]["live_rmse"] == 40.0
    assert by_metric["y_aqi"]["ratio"] == 2.0
    assert by_metric["y_temp"]["status"] == "OK"
    assert by_metric["y_raining"]["live_rmse"] == 0.0


def test_check_model_drift_empty_inputs() -> None:
    empty = check_model_drift([], pl.DataFrame({"time": []}), {"y_aqi": 20.0})
    assert empty["drifted"] is False
    assert empty["rows"] == []


def test_atmos_eda_exposes_drift_functions() -> None:
    assert callable(atmos_eda.check_data_drift)
    assert callable(atmos_eda.check_model_drift)
