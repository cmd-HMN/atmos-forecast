from __future__ import annotations

from typing import Any

from agents.state import AgentState
from tools.report import generate_weather_report, save_weather_report


def report_node(state: AgentState) -> dict[str, Any]:
    metrics = dict(state.get("forecast_metrics", {}))
    hazards = list(state.get("hazards", []))
    trigger = (
        "alert" if state.get("has_new_alerts") else str(state.get("trigger", "daily"))
    )
    llm_fn = state.get("llm_fn") if state.get("use_llm", True) else None

    hourly = list(state.get("forecast_result", {}).get("hourly", []))
    report = generate_weather_report(
        forecast=metrics,
        alerts=hazards,
        trigger=trigger,
        llm_fn=llm_fn,
        ledger_dir=state.get("ledger_dir"),
        log_call=True,
        hourly=hourly or None,
    )
    if not state.get("write_report", True):
        return {
            "weather_report": report,
            "report_path": None,
        }

    saved_path = save_weather_report(
        report,
        reports_dir=state.get("reports_dir"),
        ledger_dir=state.get("ledger_dir"),
        hourly=hourly or None,
    )
    return {
        "weather_report": report,
        "report_path": str(saved_path),
    }
