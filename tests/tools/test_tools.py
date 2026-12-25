from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import polars as pl

from common.config import PROJECT_ROOT
from tests.model.test_inference import _build_fixture_workspace
from tools.alert import check_hazards, draft_audience_alerts, load_alert_prompt
from tools.common import (
    AgentCallRecord,
    DriftEvent,
    ForecastRecord,
    append_forecasts,
    call_llm_with_fallback,
    get_active_alerts,
    get_failed_agent_calls,
    get_latest_forecasts,
    get_latest_reports,
    get_matured_forecasts,
    log_agent_call,
    log_drift_event,
    save_alert_record,
)
from tools.drift import (
    alert_team_on_drift,
    check_live_data_drift,
    check_live_model_drift,
)
from tools.forecast import (
    load_champion_model,
    predict_24h_forecast,
    save_forecast_to_ledger,
)
from tools.report import (
    build_deterministic_report,
    generate_weather_report,
    load_report_prompt,
    save_weather_report,
)

FORBIDDEN_ROOTS = {"data", "eda", "preprocessing", "model", "common"}


def test_tools_isolation__imports_only_via_atmos_never_internals() -> None:
    tools_dir = PROJECT_ROOT / "tools"
    violations: list[str] = []
    for py_file in sorted(tools_dir.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in FORBIDDEN_ROOTS:
                        violations.append(
                            f"{py_file.relative_to(PROJECT_ROOT)}: import {alias.name}"
                        )
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in FORBIDDEN_ROOTS:
                    violations.append(
                        f"{py_file.relative_to(PROJECT_ROOT)}: from {node.module}"
                    )
    assert violations == []


def test_alert_rules__triggers_expected_severities() -> None:
    forecast = {
        "aqi": 325.0,
        "temp": 41.2,
        "humidity": 65.0,
        "uv_index": 9.5,
        "wind_speed": 4.0,
        "rain_mm": 0.0,
    }
    hazards = check_hazards(forecast, config_path=PROJECT_ROOT / "sample.config.yaml")
    by_metric = {h.metric: h for h in hazards}
    assert by_metric["aqi"].severity == "EMERGENCY"
    assert by_metric["temp"].severity == "WARNING"
    assert by_metric["uv_index"].severity == "WARNING"
    assert "humidity" not in by_metric
    assert "rain_mm" not in by_metric


def test_prompts_and_fallback_report__render_cleanly() -> None:
    assert "General Public" in load_alert_prompt()
    assert "Daily Meteorologist" in load_report_prompt()

    forecast = {"aqi": 210.0, "temp": 34.0, "rain_mm": 0.0}
    hazards = check_hazards(forecast, config_path=PROJECT_ROOT / "sample.config.yaml")
    rep = build_deterministic_report(forecast, hazards, trigger="alert")
    assert rep.alert_count == 1
    assert "210.0" in rep.markdown_body
    assert "WARNING" in rep.markdown_body


def test_ledger_tools__roundtrip_via_atmos_data(tmp_path: Path) -> None:
    forecasts = [
        ForecastRecord(
            issue_time_utc="2026-12-07T12:00:00Z",
            forecast_time_utc="2026-12-08T12:00:00Z",
            metric="y_aqi",
            forecast=150.0,
            model_key="linear_v4_tab_scaled",
        ),
        ForecastRecord(
            issue_time_utc="2026-12-08T12:00:00Z",
            forecast_time_utc="2026-12-09T12:00:00Z",
            metric="y_temp",
            forecast=22.5,
            model_key="linear_v4_tab_scaled",
        ),
    ]
    path = save_forecast_to_ledger(forecasts, push=False, base_dir=tmp_path)
    assert path.exists()
    assert len(get_latest_forecasts(limit=2, base_dir=tmp_path)) == 2
    matured = get_matured_forecasts(
        now_utc="2026-12-08T18:00:00Z",
        base_dir=tmp_path,
    )
    assert [row["metric"] for row in matured] == ["y_aqi"]

    append_forecasts([forecasts[0]], base_dir=tmp_path)
    assert len(get_latest_forecasts(limit=10, base_dir=tmp_path)) == 3

    log_agent_call(
        AgentCallRecord("2026-12-08T10:00:00Z", "alert", "groq", "p", "r", 12.0, "ok"),
        base_dir=tmp_path,
    )
    log_agent_call(
        AgentCallRecord(
            "2026-12-08T11:00:00Z",
            "report",
            "groq",
            "p",
            "",
            5000.0,
            "error",
            "timeout",
        ),
        base_dir=tmp_path,
    )
    failed = get_failed_agent_calls(limit=10, base_dir=tmp_path)
    assert len(failed) == 1
    assert failed[0]["agent_name"] == "report"

    drift_path = log_drift_event(
        DriftEvent(
            "2026-12-08T12:00:00Z",
            "y_aqi",
            "data_drift",
            0.3,
            0.2,
            "retrain",
        ),
        base_dir=tmp_path,
    )
    assert drift_path.exists()

    save_alert_record(
        {"time_utc": "2026-12-08T08:00:00Z", "metric": "y_aqi", "severity": "WARNING"},
        base_dir=tmp_path,
    )
    active = get_active_alerts(
        hours=24,
        now_utc="2026-12-08T12:00:00Z",
        base_dir=tmp_path,
    )
    assert len(active) == 1
    assert active[0]["metric"] == "y_aqi"


def test_forecast_tools__load_champion_and_predict_24h(tmp_path: Path) -> None:
    cfg = _build_fixture_workspace(tmp_path)
    loaded = load_champion_model(config_path=cfg, root=tmp_path)
    assert loaded["registry_key"] == "linear_v4_tab_scaled"

    result = predict_24h_forecast(config_path=cfg, root=tmp_path)
    assert result["registry_key"] == "linear_v4_tab_scaled"
    assert result["horizon_hours"] == 24
    assert "y_aqi" in result["predictions"]


def test_llm_fallback_alert_and_report_tools(tmp_path: Path) -> None:
    fallback_res = call_llm_with_fallback(
        "report",
        "prompt text",
        "deterministic fallback",
        ledger_dir=tmp_path,
    )
    assert fallback_res["used_fallback"] is True
    assert fallback_res["text"] == "deterministic fallback"
    assert len(get_failed_agent_calls(limit=10, base_dir=tmp_path)) == 1

    ok_res = call_llm_with_fallback(
        "report",
        "prompt text",
        "fallback",
        llm_fn=lambda _p: "custom brain reply",
        ledger_dir=tmp_path,
    )
    assert ok_res["used_fallback"] is False
    assert ok_res["text"] == "custom brain reply"

    forecast = {"aqi": 215.0, "temp": 34.0}
    hazards = check_hazards(forecast, config_path=PROJECT_ROOT / "sample.config.yaml")
    drafted = draft_audience_alerts(hazards, forecast, ledger_dir=tmp_path)
    assert drafted["alert_count"] == 1
    assert drafted["saved_path"] is not None
    assert "general_public" in drafted["audiences"]
    assert "used_fallback" not in drafted
    assert "fallback" not in drafted["message"].lower()

    report = generate_weather_report(forecast, hazards)
    hourly_sample = [
        {
            "issue_time_utc": "2026-12-08T10:00:00+00:00",
            "forecast_time_utc": "2026-12-09T10:00:00+00:00",
            "predictions": {
                "y_aqi": 215.0,
                "y_temp": 34.0,
                "y_humidity": 65.0,
                "y_uv_index": 5.0,
                "y_wind_speed": 3.0,
                "y_raining": 0.0,
                "y_rain_wet_mm": 0.0,
            },
        },
        {
            "issue_time_utc": "2026-12-08T11:00:00+00:00",
            "forecast_time_utc": "2026-12-09T11:00:00+00:00",
            "predictions": {
                "y_aqi": 195.0,
                "y_temp": 32.0,
                "y_humidity": 70.0,
                "y_uv_index": 4.0,
                "y_wind_speed": 2.5,
                "y_raining": 1.0,
                "y_rain_wet_mm": 1.4,
            },
        },
    ]
    saved_report = save_weather_report(
        report,
        reports_dir=tmp_path / "reports",
        ledger_dir=tmp_path,
        hourly=hourly_sample,
    )
    assert saved_report.is_file()
    assert (tmp_path / "reports" / "README.md").is_file()
    assert (tmp_path / "reports" / "latest_forecast.png").is_file()
    assert len(get_latest_reports(limit=5, base_dir=tmp_path)) == 1
    body = saved_report.read_text(encoding="utf-8")
    assert "215.0" in body
    assert "![24-Hour Forecast](latest_forecast.png)" in body


def test_drift_tools__data_model_and_team_alert(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    ref_df = pl.DataFrame({"aqi": rng.normal(100.0, 10.0, 120)})
    cur_df = pl.DataFrame({"aqi": rng.normal(190.0, 10.0, 80)})

    data_drift = check_live_data_drift(
        cols=["aqi"],
        reference_df=ref_df,
        current_df=cur_df,
        ledger_dir=tmp_path,
    )
    assert data_drift["drifted"] is True
    assert len(data_drift["events"]) == 1

    append_forecasts(
        [
            ForecastRecord(
                issue_time_utc="2026-12-07T12:00:00Z",
                forecast_time_utc="2026-12-08T12:00:00Z",
                metric="y_aqi",
                forecast=160.0,
                model_key="linear_v4_tab_scaled",
            )
        ],
        base_dir=tmp_path,
    )
    actuals_df = pl.DataFrame({"time": ["2026-12-08T12:00:00Z"], "aqi": [100.0]})
    model_drift = check_live_model_drift(
        config_path=PROJECT_ROOT / "sample.config.yaml",
        now_utc="2026-12-08T18:00:00Z",
        actuals_df=actuals_df,
        baseline_rmse={"y_aqi": 20.0},
        ledger_dir=tmp_path,
    )
    assert model_drift["drifted"] is True
    assert model_drift["drifted_metrics"] == ["y_aqi"]

    notified = alert_team_on_drift(
        model_drift["events"],
        ledger_dir=tmp_path,
        push=False,
    )
    assert notified["logged"] == 1
    assert "model_drift:y_aqi" in notified["summary"]
    assert Path(PROJECT_ROOT / "tools" / "README.md").is_file()
