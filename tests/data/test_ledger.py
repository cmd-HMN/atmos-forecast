from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from atmos import data as atmos_data
from data.core.exceptions import DataValidationError
from data.storage.ledger import (
    AGENT_CALLS_FILE,
    ALERTS_FILE,
    DRIFT_EVENTS_FILE,
    FORECASTS_FILE,
    append_forecasts,
    get_active_alerts,
    get_failed_agent_calls,
    get_latest_forecasts,
    get_matured_forecasts,
    log_agent_call,
    log_drift_event,
    save_alert_record,
)


@dataclass(frozen=True)
class _SampleForecast:
    issue_time_utc: str
    forecast_time_utc: str
    metric: str
    forecast: float
    model_key: str


@dataclass(frozen=True)
class _SampleCall:
    time_utc: str
    agent_name: str
    provider: str
    prompt: str
    response: str
    latency_ms: float
    status: str
    error: str = ""


@dataclass(frozen=True)
class _SampleDrift:
    time_utc: str
    metric: str
    drift_type: str
    score: float
    threshold: float
    action_taken: str


def test_forecasts_append_latest_and_matured(tmp_path: Path) -> None:
    records = [
        _SampleForecast(
            issue_time_utc="2026-12-07T12:00:00Z",
            forecast_time_utc="2026-12-08T12:00:00Z",
            metric="y_aqi",
            forecast=112.5,
            model_key="linear_v4_tab_scaled",
        ),
        {
            "issue_time_utc": "2026-12-08T12:00:00Z",
            "forecast_time_utc": "2026-12-09T12:00:00Z",
            "metric": "y_temp",
            "forecast": 24.3,
            "model_key": "linear_v4_tab_scaled",
        },
    ]

    path = append_forecasts(records, base_dir=tmp_path)
    assert path == tmp_path / FORECASTS_FILE
    assert path.exists()

    latest_one = get_latest_forecasts(limit=1, base_dir=tmp_path)
    assert len(latest_one) == 1
    assert latest_one[0]["metric"] == "y_temp"

    assert get_latest_forecasts(limit=0, base_dir=tmp_path) == []

    matured = get_matured_forecasts(
        now_utc="2026-12-08T18:00:00Z",
        base_dir=tmp_path,
    )
    assert len(matured) == 1
    assert matured[0]["metric"] == "y_aqi"


def test_forecasts_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(DataValidationError):
        append_forecasts([], base_dir=tmp_path)

    with pytest.raises(DataValidationError):
        append_forecasts([{"metric": "y_aqi"}], base_dir=tmp_path)

    with pytest.raises(DataValidationError):
        append_forecasts(
            [
                {
                    "issue_time_utc": "not-a-date",
                    "forecast_time_utc": "2026-12-09T12:00:00Z",
                    "metric": "y_aqi",
                    "forecast": 100.0,
                    "model_key": "v4",
                }
            ],
            base_dir=tmp_path,
        )

    with pytest.raises(DataValidationError):
        append_forecasts(
            [
                {
                    "issue_time_utc": "2026-12-08T12:00:00Z",
                    "forecast_time_utc": "2026-12-09T12:00:00Z",
                    "metric": "y_aqi",
                    "forecast": True,
                    "model_key": "v4",
                }
            ],
            base_dir=tmp_path,
        )

    with pytest.raises(DataValidationError):
        get_latest_forecasts(limit=-1, base_dir=tmp_path)


def test_agent_calls_and_failed_filter(tmp_path: Path) -> None:
    ok_call = _SampleCall(
        time_utc="2026-12-08T10:00:00Z",
        agent_name="report",
        provider="groq",
        prompt="summarize",
        response="clear skies",
        latency_ms=120.5,
        status="ok",
    )
    err_call = {
        "time_utc": "2026-12-08T11:00:00Z",
        "agent_name": "alert",
        "provider": "groq",
        "prompt": "draft alert",
        "response": "",
        "latency_ms": 5000.0,
        "status": "error",
        "error": "timeout",
    }

    path = log_agent_call(ok_call, base_dir=tmp_path)
    log_agent_call(err_call, base_dir=tmp_path)

    assert path == tmp_path / AGENT_CALLS_FILE
    failed = get_failed_agent_calls(limit=10, base_dir=tmp_path)
    assert len(failed) == 1
    assert failed[0]["agent_name"] == "alert"
    assert failed[0]["error"] == "timeout"
    assert get_failed_agent_calls(limit=0, base_dir=tmp_path) == []

    with pytest.raises(DataValidationError):
        get_failed_agent_calls(limit=-1, base_dir=tmp_path)


def test_drift_event_logging(tmp_path: Path) -> None:
    event = _SampleDrift(
        time_utc="2026-12-08T12:00:00Z",
        metric="y_aqi",
        drift_type="model",
        score=29.4,
        threshold=25.0,
        action_taken="trigger_retrain",
    )
    path = log_drift_event(event, base_dir=tmp_path)
    assert path == tmp_path / DRIFT_EVENTS_FILE
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert '"trigger_retrain"' in lines[0]

    with pytest.raises(DataValidationError):
        log_drift_event({"metric": "y_aqi"}, base_dir=tmp_path)


def test_alerts_save_and_active_window(tmp_path: Path) -> None:
    old_alert = {
        "time_utc": "2026-12-06T00:00:00Z",
        "metric": "y_aqi",
        "severity": "high",
    }
    fresh_alert = {
        "time_utc": "2026-12-08T06:00:00Z",
        "metric": "y_uv_index",
        "severity": "moderate",
    }
    auto_ts_alert = {"metric": "y_temp", "severity": "warning"}

    path = save_alert_record(old_alert, base_dir=tmp_path)
    save_alert_record(fresh_alert, base_dir=tmp_path)
    save_alert_record(auto_ts_alert, base_dir=tmp_path)

    assert path == tmp_path / ALERTS_FILE
    active = get_active_alerts(
        hours=24,
        now_utc="2026-12-08T12:00:00Z",
        base_dir=tmp_path,
    )
    assert len(active) == 1
    assert active[0]["metric"] == "y_uv_index"

    with pytest.raises(DataValidationError):
        save_alert_record({}, base_dir=tmp_path)

    with pytest.raises(DataValidationError):
        get_active_alerts(hours=-1, base_dir=tmp_path)


def test_missing_ledger_returns_empty_and_corrupt_raises(tmp_path: Path) -> None:
    assert get_latest_forecasts(base_dir=tmp_path) == []
    assert get_matured_forecasts(base_dir=tmp_path) == []
    assert get_failed_agent_calls(base_dir=tmp_path) == []
    assert get_active_alerts(base_dir=tmp_path) == []

    bad_file = tmp_path / FORECASTS_FILE
    bad_file.write_text("{bad json\n", encoding="utf-8")
    with pytest.raises(DataValidationError):
        get_latest_forecasts(base_dir=tmp_path)


def test_atmos_data_exposes_all_ledger_functions() -> None:
    expected = (
        "append_forecasts",
        "get_latest_forecasts",
        "get_matured_forecasts",
        "log_agent_call",
        "get_failed_agent_calls",
        "log_drift_event",
        "save_alert_record",
        "get_active_alerts",
    )
    for name in expected:
        assert callable(getattr(atmos_data, name))
