from __future__ import annotations

from typing import Any

from agents.state import AgentState, predictions_to_alert_metrics
from tools.common.schemas import ForecastRecord
from tools.forecast import predict_24h_forecast, save_forecast_to_ledger


def forecast_node(state: AgentState) -> dict[str, Any]:
    result = predict_24h_forecast(
        config_path=state.get("config_path"),
        root=state.get("root"),
    )
    predictions: dict[str, float] = {
        str(k): float(v) for k, v in dict(result.get("predictions", {})).items()
    }
    issue_utc = str(result["issue_time_utc"])
    forecast_utc = str(result["forecast_time_utc"])
    model_key = str(result["registry_key"])

    records = [
        ForecastRecord(
            issue_time_utc=issue_utc,
            forecast_time_utc=forecast_utc,
            metric=metric,
            forecast=value,
            model_key=model_key,
        )
        for metric, value in predictions.items()
    ]
    ledger_path = save_forecast_to_ledger(
        records,
        push=bool(state.get("push", False)),
        base_dir=state.get("ledger_dir"),
    )
    return {
        "forecast_result": result,
        "forecast_metrics": predictions_to_alert_metrics(predictions),
        "forecast_records": records,
        "forecast_ledger_path": str(ledger_path),
    }
