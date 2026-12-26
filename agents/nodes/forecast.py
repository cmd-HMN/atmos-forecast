from __future__ import annotations

from typing import Any

from agents.state import AgentState, predictions_to_alert_metrics
from tools.common.schemas import ForecastRecord
from tools.forecast import (
    predict_24h_forecast,
    save_family_predictions,
    save_forecast_to_ledger,
)


def forecast_node(state: AgentState) -> dict[str, Any]:
    result = predict_24h_forecast(
        config_path=state.get("config_path"),
        root=state.get("root"),
    )
    predictions: dict[str, float] = {
        str(k): float(v) for k, v in dict(result.get("predictions", {})).items()
    }
    model_key = str(result["registry_key"])
    hourly = list(result.get("hourly", []))

    records: list[ForecastRecord] = []
    if hourly:
        for entry in hourly:
            entry_issue = str(entry["issue_time_utc"])
            entry_fc = str(entry["forecast_time_utc"])
            for metric, value in dict(entry.get("predictions", {})).items():
                records.append(
                    ForecastRecord(
                        issue_time_utc=entry_issue,
                        forecast_time_utc=entry_fc,
                        metric=str(metric),
                        forecast=float(value),
                        model_key=model_key,
                    )
                )
    else:
        issue_utc = str(result["issue_time_utc"])
        forecast_utc = str(result["forecast_time_utc"])
        for metric, value in predictions.items():
            records.append(
                ForecastRecord(
                    issue_time_utc=issue_utc,
                    forecast_time_utc=forecast_utc,
                    metric=metric,
                    forecast=value,
                    model_key=model_key,
                )
            )
    ledger_path = save_forecast_to_ledger(
        records,
        push=False,
        base_dir=state.get("ledger_dir"),
    )
    ledger_dir = state.get("ledger_dir")
    pred_dir = (ledger_dir.parent / "predictions") if ledger_dir is not None else None
    saved_family_preds = save_family_predictions(
        config_path=state.get("config_path"),
        root=state.get("root"),
        predictions_dir=pred_dir,
        push=bool(state.get("push", False)),
        use_rich=bool(state.get("use_rich", False)),
    )
    return {
        "forecast_result": result,
        "forecast_metrics": predictions_to_alert_metrics(predictions),
        "forecast_records": records,
        "forecast_ledger_path": str(ledger_path),
        "family_predictions_paths": saved_family_preds,
    }
