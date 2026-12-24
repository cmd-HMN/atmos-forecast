from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, TypedDict

from tools.common.schemas import (
    DriftEvent,
    ForecastRecord,
    HazardAlert,
    WeatherReportRecord,
)

_PREDICTION_TO_ALERT_METRIC: dict[str, str] = {
    "y_aqi": "aqi",
    "y_temp": "temp",
    "y_humidity": "humidity",
    "y_uv_index": "uv_index",
    "y_wind_speed": "wind_speed",
    "y_rain_wet_mm": "rain_mm",
}


class AgentState(TypedDict, total=False):
    trigger: str
    config_path: Path | dict[str, Any] | None
    root: Path | None
    ledger_dir: Path | None
    reports_dir: Path | None
    push: bool
    retrain_on_drift: bool
    device: str | None
    use_llm: bool
    use_rich: bool
    write_report: bool
    llm_fn: Callable[[str], str] | None
    now_utc: str | None
    drift_reference_df: Any
    drift_current_df: Any
    actuals_df: Any
    baseline_rmse: dict[str, float] | None
    forecast_result: dict[str, Any]
    forecast_metrics: dict[str, float]
    forecast_records: list[ForecastRecord]
    forecast_ledger_path: str
    hazards: list[HazardAlert]
    alert_payload: dict[str, Any] | None
    has_new_alerts: bool
    data_drift: dict[str, Any]
    model_drift: dict[str, Any]
    drift_events: list[DriftEvent]
    drift_alert: dict[str, Any] | None
    retrain_result: dict[str, Any] | None
    weather_report: WeatherReportRecord | None
    report_path: str | None
    errors: list[str]


def predictions_to_alert_metrics(predictions: dict[str, float]) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for pred_key, alert_key in _PREDICTION_TO_ALERT_METRIC.items():
        if pred_key in predictions:
            metrics[alert_key] = float(predictions[pred_key])
    if "y_raining" in predictions and float(predictions["y_raining"]) < 0.5:
        metrics["rain_mm"] = 0.0
    return metrics
