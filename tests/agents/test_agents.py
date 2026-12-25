from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from rich.console import Console

from agents.cli.parser import build_parser
from agents.display import render_agent_summary
from agents.graph import run_agents, should_run_report
from agents.llm import make_groq_llm_fn
from atmos import agents as atmos_agents
from tests.model.test_inference import _build_fixture_workspace


def _stable_drift_frames() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    rng = np.random.default_rng(19)
    ref_df = pl.DataFrame({"aqi": rng.normal(90.0, 5.0, 120)})
    cur_df = pl.DataFrame({"aqi": rng.normal(91.0, 5.0, 80)})
    actuals_df = pl.DataFrame({"time": ["2026-12-08T12:00:00Z"], "aqi": [90.0]})
    return ref_df, cur_df, actuals_df


def test_hourly_run_without_hazards_skips_weather_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _build_fixture_workspace(tmp_path)
    ref_df, cur_df, actuals_df = _stable_drift_frames()

    monkeypatch.setattr(
        "agents.nodes.forecast.predict_24h_forecast",
        lambda **_kw: {
            "registry_key": "linear_v4_tab_scaled",
            "issue_time_utc": "2026-12-08T12:00:00+00:00",
            "forecast_time_utc": "2026-12-09T12:00:00+00:00",
            "horizon_hours": 24,
            "predictions": {
                "y_aqi": 75.0,
                "y_temp": 24.0,
                "y_humidity": 55.0,
                "y_uv_index": 4.0,
                "y_wind_speed": 3.0,
                "y_raining": 0.0,
                "y_rain_wet_mm": 0.0,
            },
        },
    )

    state = run_agents(
        trigger="hourly",
        config_path=cfg,
        root=tmp_path,
        ledger_dir=tmp_path / "ledger",
        reports_dir=tmp_path / "reports",
        use_llm=False,
        use_rich=False,
        drift_reference_df=ref_df,
        drift_current_df=cur_df,
        actuals_df=actuals_df,
        baseline_rmse={"y_aqi": 20.0},
    )
    assert state.get("has_new_alerts") is False
    assert state.get("report_path") is None
    ledger_path = state.get("forecast_ledger_path")
    assert ledger_path is not None
    assert Path(ledger_path).is_file()


def test_hourly_run_with_hazard_triggers_alert_and_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _build_fixture_workspace(tmp_path)
    ref_df, cur_df, actuals_df = _stable_drift_frames()

    monkeypatch.setattr(
        "agents.nodes.forecast.predict_24h_forecast",
        lambda **_kw: {
            "registry_key": "linear_v4_tab_scaled",
            "issue_time_utc": "2026-12-08T12:00:00+00:00",
            "forecast_time_utc": "2026-12-09T12:00:00+00:00",
            "horizon_hours": 24,
            "predictions": {
                "y_aqi": 320.0,
                "y_temp": 41.5,
                "y_humidity": 60.0,
                "y_uv_index": 9.5,
                "y_wind_speed": 3.0,
                "y_raining": 0.0,
                "y_rain_wet_mm": 0.0,
            },
        },
    )

    calls: list[str] = []

    def _fake_llm(prompt: str) -> str:
        calls.append(prompt)
        return "Groq generated advisory."

    state = run_agents(
        trigger="hourly",
        config_path=cfg,
        root=tmp_path,
        ledger_dir=tmp_path / "ledger",
        reports_dir=tmp_path / "reports",
        use_llm=True,
        use_rich=False,
        llm_fn=_fake_llm,
        drift_reference_df=ref_df,
        drift_current_df=cur_df,
        actuals_df=actuals_df,
        baseline_rmse={"y_aqi": 20.0},
    )
    assert state.get("has_new_alerts") is True
    assert len(state.get("hazards", [])) >= 2
    assert len(calls) == 0
    report_path = state.get("report_path")
    assert report_path is not None
    assert Path(report_path).is_file()
    rendered = Path(report_path).read_text(encoding="utf-8")
    assert "Groq generated advisory." not in rendered
    assert "Active Hazard Alerts" in rendered
    assert "fallback" not in rendered.lower()


def test_daily_run_and_drift_triggers_retrain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _build_fixture_workspace(tmp_path)
    rng = np.random.default_rng(29)
    ref_df = pl.DataFrame({"aqi": rng.normal(80.0, 5.0, 120)})
    cur_df = pl.DataFrame({"aqi": rng.normal(200.0, 5.0, 80)})
    actuals_df = pl.DataFrame({"time": ["2026-12-08T12:00:00Z"], "aqi": [90.0]})

    retrained: list[bool] = []
    monkeypatch.setattr(
        "agents.nodes.drift.trigger_extra_training",
        lambda **_kw: retrained.append(True) or {"status": "retrained"},
    )

    state_data_only = run_agents(
        trigger="daily",
        config_path=cfg,
        root=tmp_path,
        ledger_dir=tmp_path / "ledger_data_only",
        reports_dir=tmp_path / "reports",
        retrain_on_drift=True,
        use_llm=False,
        use_rich=False,
        drift_reference_df=ref_df,
        drift_current_df=cur_df,
        actuals_df=actuals_df,
        baseline_rmse={"y_aqi": 20.0},
    )
    assert state_data_only.get("data_drift", {}).get("drifted") is True
    assert state_data_only.get("drift_alert") is not None
    assert state_data_only.get("retrain_result") is None
    assert retrained == []

    no_file_dir = tmp_path / "no_reports"
    state_noreport = run_agents(
        trigger="daily",
        config_path=cfg,
        root=tmp_path,
        ledger_dir=tmp_path / "ledger_noreport",
        reports_dir=no_file_dir,
        use_llm=False,
        use_rich=False,
        write_report=False,
        drift_reference_df=ref_df,
        drift_current_df=cur_df,
        actuals_df=actuals_df,
        baseline_rmse={"y_aqi": 20.0},
    )
    assert state_noreport.get("weather_report") is not None
    assert state_noreport.get("report_path") is None
    assert not no_file_dir.exists()

    from tools.common import ForecastRecord, append_forecasts

    ledger_model = tmp_path / "ledger_model"
    append_forecasts(
        [
            ForecastRecord(
                issue_time_utc="2026-12-07T12:00:00Z",
                forecast_time_utc="2026-12-08T12:00:00Z",
                metric="y_aqi",
                forecast=170.0,
                model_key="linear_v4_tab_scaled",
            )
        ],
        base_dir=ledger_model,
    )
    state_model = run_agents(
        trigger="daily",
        config_path=cfg,
        root=tmp_path,
        ledger_dir=ledger_model,
        reports_dir=tmp_path / "reports",
        now_utc="2026-12-08T18:00:00Z",
        retrain_on_drift=True,
        use_llm=False,
        use_rich=False,
        drift_reference_df=ref_df,
        drift_current_df=cur_df,
        actuals_df=actuals_df,
        baseline_rmse={"y_aqi": 20.0},
    )
    assert state_model.get("model_drift", {}).get("drifted") is True
    assert retrained == [True]
    assert state_model.get("retrain_result") == {"status": "retrained"}
    assert state_model.get("report_path") is not None


def test_make_groq_llm_fn_missing_and_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr("agents.llm.load_dotenv", lambda *_a, **_kw: False)
    assert make_groq_llm_fn() is None

    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    class _FakeResp:
        ok = True
        status_code = 200
        text = ""

        def json(self) -> dict[str, Any]:
            return {"choices": [{"message": {"content": "Clear weather ahead."}}]}

    monkeypatch.setattr("agents.llm.requests.post", lambda *_a, **_kw: _FakeResp())
    fn = make_groq_llm_fn(model="llama-test")
    assert fn is not None
    assert fn("hello") == "Clear weather ahead."


def test_routing_cli_and_atmos_exports() -> None:
    assert (
        should_run_report({"trigger": "daily", "has_new_alerts": False})
        == "weather_report"
    )
    assert (
        should_run_report({"trigger": "hourly", "has_new_alerts": True})
        == "weather_report"
    )
    assert (
        should_run_report({"trigger": "hourly", "has_new_alerts": False}) == "__end__"
    )

    args = build_parser().parse_args(
        ["--trigger", "daily", "--no-llm", "--norich", "--noreport"]
    )
    assert args.trigger == "daily"
    assert args.no_llm is True
    assert args.norich is True
    assert args.noreport is True
    assert callable(atmos_agents.build_agent_graph)
    assert callable(atmos_agents.run_agents)

    buf_console = Console(record=True)
    render_agent_summary(
        {"forecast_metrics": {"aqi": 120.0}, "hazards": [], "drift_events": []},
        trigger="daily",
        use_rich=True,
        console=buf_console,
    )
    rendered = buf_console.export_text()
    assert "Agents run complete (trigger=daily)" in rendered
    assert "aqi=120.00" in rendered
