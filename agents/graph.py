from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from langgraph.graph import END, START, StateGraph

from agents.llm import make_groq_llm_fn
from agents.nodes import alert_node, drift_node, forecast_node, report_node
from agents.state import AgentState
from tools.common import pull_ledger_from_store, sync_ledger_to_store


def should_run_report(state: AgentState) -> str:
    if state.get("trigger") == "daily" or state.get("has_new_alerts"):
        return "weather_report"
    return END


def build_agent_graph() -> Any:
    builder: StateGraph[AgentState] = StateGraph(AgentState)
    builder.add_node("forecast", forecast_node)
    builder.add_node("alert", alert_node)
    builder.add_node("drift", drift_node)
    builder.add_node("weather_report", report_node)

    builder.add_edge(START, "forecast")
    builder.add_edge("forecast", "alert")
    builder.add_edge("alert", "drift")
    builder.add_conditional_edges(
        "drift",
        should_run_report,
        {"weather_report": "weather_report", END: END},
    )
    builder.add_edge("weather_report", END)
    return builder.compile()


def run_agents(
    trigger: str = "hourly",
    config_path: Path | dict[str, Any] | None = None,
    root: Path | None = None,
    ledger_dir: Path | None = None,
    reports_dir: Path | None = None,
    push: bool = False,
    pull_ledger: bool = False,
    retrain_on_drift: bool = False,
    use_llm: bool = True,
    llm_fn: Callable[[str], str] | None = None,
    now_utc: str | None = None,
    drift_reference_df: Any = None,
    drift_current_df: Any = None,
    actuals_df: Any = None,
    baseline_rmse: dict[str, float] | None = None,
) -> AgentState:
    if trigger not in ("hourly", "daily"):
        raise ValueError(
            f"Unsupported trigger '{trigger}'; expected 'hourly' or 'daily'"
        )

    if pull_ledger:
        pull_ledger_from_store(
            local_dir=ledger_dir.parent if ledger_dir is not None else None
        )

    resolved_llm = llm_fn
    if resolved_llm is None and use_llm:
        resolved_llm = make_groq_llm_fn()

    initial_state: AgentState = {
        "trigger": trigger,
        "config_path": config_path,
        "root": root,
        "ledger_dir": ledger_dir,
        "reports_dir": reports_dir,
        "push": push,
        "retrain_on_drift": retrain_on_drift,
        "use_llm": use_llm,
        "llm_fn": resolved_llm,
        "now_utc": now_utc,
        "drift_reference_df": drift_reference_df,
        "drift_current_df": drift_current_df,
        "actuals_df": actuals_df,
        "baseline_rmse": baseline_rmse,
        "errors": [],
    }
    graph = build_agent_graph()
    final_state: AgentState = graph.invoke(initial_state)

    if push:
        sync_ledger_to_store(
            local_dir=ledger_dir.parent if ledger_dir is not None else None
        )
    return final_state
