from __future__ import annotations

from pathlib import Path
from typing import Any

from agents.state import AgentState
from tools.alert import check_hazards, draft_audience_alerts


def alert_node(state: AgentState) -> dict[str, Any]:
    metrics = dict(state.get("forecast_metrics", {}))
    raw_cfg = state.get("config_path")
    cfg_path = raw_cfg if isinstance(raw_cfg, Path) else None
    hazards = check_hazards(metrics, config_path=cfg_path)

    if not hazards:
        return {
            "hazards": [],
            "alert_payload": None,
            "has_new_alerts": False,
        }

    llm_fn = state.get("llm_fn") if state.get("use_llm", True) else None
    payload = draft_audience_alerts(
        hazards=hazards,
        forecast=metrics,
        llm_fn=llm_fn,
        ledger_dir=state.get("ledger_dir"),
        save=True,
    )
    return {
        "hazards": hazards,
        "alert_payload": payload,
        "has_new_alerts": True,
    }
