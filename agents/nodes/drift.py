from __future__ import annotations

from pathlib import Path
from typing import Any

from agents.state import AgentState
from tools.common.schemas import DriftEvent
from tools.drift import (
    alert_team_on_drift,
    check_live_data_drift,
    check_live_model_drift,
    trigger_extra_training,
)


def drift_node(state: AgentState) -> dict[str, Any]:
    cfg = state.get("config_path")
    ledger_dir = state.get("ledger_dir")
    root = state.get("root")

    data_drift = check_live_data_drift(
        config_path=cfg,
        reference_df=state.get("drift_reference_df"),
        current_df=state.get("drift_current_df"),
        ledger_dir=ledger_dir,
        log_events=False,
    )
    model_drift = check_live_model_drift(
        config_path=cfg,
        now_utc=state.get("now_utc"),
        actuals_df=state.get("actuals_df"),
        baseline_rmse=state.get("baseline_rmse"),
        ledger_dir=ledger_dir,
        root=root,
        log_events=False,
    )

    events: list[DriftEvent] = [
        *list(data_drift.get("events", [])),
        *list(model_drift.get("events", [])),
    ]
    drift_alert: dict[str, Any] | None = None
    retrain_result: dict[str, Any] | None = None

    if events:
        drift_alert = alert_team_on_drift(
            events,
            ledger_dir=ledger_dir,
            push=False,
        )
        if state.get("retrain_on_drift", False) and model_drift.get("drifted"):
            cfg_path = cfg if isinstance(cfg, Path) else None
            model_events = list(model_drift.get("events", []))
            max_score = max(
                (float(getattr(ev, "score", 0.0)) for ev in model_events),
                default=0.0,
            )
            drift_severity = (
                "high" if len(model_events) >= 2 or max_score >= 1.6 else "moderate"
            )
            retrain_result = trigger_extra_training(
                config_path=cfg_path,
                push=bool(state.get("push", False)),
                use_rich=bool(state.get("use_rich", True)),
                device=state.get("device"),
                drift_severity=drift_severity,
            )

    return {
        "data_drift": data_drift,
        "model_drift": model_drift,
        "drift_events": events,
        "drift_alert": drift_alert,
        "retrain_result": retrain_result,
    }
