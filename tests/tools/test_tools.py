from __future__ import annotations

import ast
from pathlib import Path

import pytest

from common.config import PROJECT_ROOT
from tests.model.test_inference import _build_fixture_workspace
from tools.alert import check_hazards, load_alert_prompt
from tools.common import (
    AgentCallRecord,
    DriftEvent,
    ForecastRecord,
    append_forecasts,
    call_llm_with_fallback,
    get_active_alerts,
    get_failed_agent_calls,
    get_latest_forecasts,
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
    build_fallback_report,
    generate_weather_report,
    load_report_prompt,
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
    rep = build_fallback_report(forecast, hazards, trigger="alert")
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


def test_todo_stubs__raise_not_implemented_error() -> None:
    with pytest.raises(NotImplementedError):
        call_llm_with_fallback("alert", "prompt", "fallback")
    with pytest.raises(NotImplementedError):
        generate_weather_report({"aqi": 100.0}, [])
    with pytest.raises(NotImplementedError):
        check_live_data_drift()
    with pytest.raises(NotImplementedError):
        check_live_model_drift()
    with pytest.raises(NotImplementedError):
        alert_team_on_drift([])
    assert Path(PROJECT_ROOT / "tools" / "README.md").is_file()
