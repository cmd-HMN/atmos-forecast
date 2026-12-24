from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from langgraph.graph import END, START, StateGraph

from agents.display import log_node_update, log_stage
from agents.llm import make_groq_llm_fn
from agents.nodes import alert_node, drift_node, forecast_node, report_node
from agents.state import AgentState
from common.eta import ETATracker
from tools.common import pull_ledger_from_store, sync_ledger_to_store

_NODE_LABELS: dict[str, str] = {
    "forecast": "Forecast Agent: 24h KPI inference & ledger write",
    "alert": "Alert Agent: hazard checks & audience alerts",
    "drift": "Drift Agent: live data & model drift audit",
    "weather_report": "Weather Report Agent: drafting & saving briefing",
}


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
    device: str | None = None,
    use_llm: bool = True,
    use_rich: bool = True,
    write_report: bool = True,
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
        log_stage("SYNC", "Pulling ledger from Hopsworks...", use_rich=use_rich)
        pulled = pull_ledger_from_store(
            local_dir=ledger_dir.parent if ledger_dir is not None else None,
            use_rich=use_rich,
        )
        log_stage(
            "SYNC",
            f"Pulled {len(pulled)} ledger file(s).",
            style="green",
            use_rich=use_rich,
        )

    resolved_llm = llm_fn
    if resolved_llm is None and use_llm:
        resolved_llm = make_groq_llm_fn()

    llm_mode = "groq" if resolved_llm is not None else "fallback"
    log_stage(
        "AGENTS",
        f"Starting LangGraph pipeline (trigger={trigger}, llm={llm_mode})",
        style="cyan",
        use_rich=use_rich,
    )

    initial_state: AgentState = {
        "trigger": trigger,
        "config_path": config_path,
        "root": root,
        "ledger_dir": ledger_dir,
        "reports_dir": reports_dir,
        "push": push,
        "retrain_on_drift": retrain_on_drift,
        "device": device,
        "use_llm": use_llm,
        "use_rich": use_rich,
        "write_report": write_report,
        "llm_fn": resolved_llm,
        "now_utc": now_utc,
        "drift_reference_df": drift_reference_df,
        "drift_current_df": drift_current_df,
        "actuals_df": actuals_df,
        "baseline_rmse": baseline_rmse,
        "errors": [],
    }
    graph = build_agent_graph()
    merged: dict[str, Any] = dict(initial_state)
    total_steps = 4 if trigger == "daily" else 3
    ran_report = False

    with ETATracker(total_steps=total_steps, use_rich=use_rich, transient=True) as eta:
        for chunk in graph.stream(initial_state, stream_mode="updates"):
            for node_name, update in chunk.items():
                if isinstance(update, dict):
                    merged.update(update)
                if (
                    node_name == "weather_report"
                    and trigger != "daily"
                    and not ran_report
                ):
                    ran_report = True
                    total_steps += 1
                    eta.set_total(total_steps)
                with eta.step(_NODE_LABELS.get(node_name, f"Completed {node_name}")):
                    pass
                log_node_update(
                    node_name,
                    cast(AgentState, merged),
                    use_rich=use_rich,
                    console=eta.console,
                )

    if push:
        log_stage("SYNC", "Pushing updated ledger to Hopsworks...", use_rich=use_rich)
        pushed = sync_ledger_to_store(
            local_dir=ledger_dir.parent if ledger_dir is not None else None,
            use_rich=use_rich,
        )
        log_stage(
            "SYNC",
            f"Pushed {len(pushed)} ledger file(s).",
            style="green",
            use_rich=use_rich,
        )

    return cast(AgentState, merged)
