from __future__ import annotations

import ast
from pathlib import Path

import pytest

from common.config import PROJECT_ROOT
from tools.alert import check_hazards, load_alert_prompt
from tools.common import (
    AgentCallRecord,
    DriftEvent,
    ForecastRecord,
    append_forecasts,
    call_llm_with_fallback,
    log_agent_call,
    log_drift_event,
)
from tools.drift import (
    alert_team_on_drift,
    check_live_data_drift,
    check_live_model_drift,
)
from tools.forecast import load_champion_model, predict_24h_forecast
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


def test_todo_stubs__raise_not_implemented_error() -> None:
    with pytest.raises(NotImplementedError):
        load_champion_model()
    with pytest.raises(NotImplementedError):
        predict_24h_forecast()
    with pytest.raises(NotImplementedError):
        append_forecasts([ForecastRecord("t0", "t1", "aqi", 150.0, "v4")])
    with pytest.raises(NotImplementedError):
        log_agent_call(AgentCallRecord("t0", "alert", "groq", "p", "r", 12.0, "ok"))
    with pytest.raises(NotImplementedError):
        log_drift_event(DriftEvent("t0", "aqi", "data_drift", 0.3, 0.2, "retrain"))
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
