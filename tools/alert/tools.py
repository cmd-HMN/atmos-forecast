from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tools.alert.rules import evaluate_forecast_hazards
from tools.common.ledger import save_alert_record
from tools.common.llm import call_llm_with_fallback, load_prompt
from tools.common.schemas import HazardAlert

ALERT_PROMPT_PATH = Path(__file__).resolve().parent / "prompts.md"


def load_alert_prompt() -> str:
    return load_prompt(ALERT_PROMPT_PATH)


def check_hazards(
    forecast: dict[str, float],
    config_path: Path | None = None,
) -> list[HazardAlert]:
    return evaluate_forecast_hazards(forecast, config_path=config_path)


def _format_fallback_alert(
    hazards: list[HazardAlert],
    forecast: dict[str, float],
) -> tuple[str, dict[str, list[str]]]:
    if not hazards:
        return "No active weather hazards.", {}
    audience_msgs: dict[str, list[str]] = {}
    lines = ["Active 24-hour weather hazard alerts:"]
    for hazard in hazards:
        msg = (
            f"[{hazard.severity}] {hazard.metric}={hazard.value:.2f} "
            f"(threshold {hazard.threshold:.2f})"
        )
        lines.append(f"- {msg}")
        for audience in hazard.audiences:
            audience_msgs.setdefault(audience, []).append(msg)
    if forecast:
        summary = ", ".join(f"{k}={v:.2f}" for k, v in sorted(forecast.items()))
        lines.append(f"Forecast snapshot: {summary}")
    return "\n".join(lines), audience_msgs


def draft_audience_alerts(
    hazards: list[HazardAlert],
    forecast: dict[str, float],
    llm_fn: Callable[[str], str] | None = None,
    ledger_dir: Path | None = None,
    save: bool = True,
) -> dict[str, Any]:
    fallback_text, by_audience = _format_fallback_alert(hazards, forecast)
    prompt = f"{load_alert_prompt()}\n\n{fallback_text}"
    llm_out = call_llm_with_fallback(
        agent_name="alert",
        prompt=prompt,
        fallback_text=fallback_text,
        llm_fn=llm_fn,
        ledger_dir=ledger_dir,
        log_call=save,
    )
    payload: dict[str, Any] = {
        "time_utc": datetime.now(UTC).isoformat(),
        "alert_count": len(hazards),
        "hazards": [
            {
                "metric": h.metric,
                "value": h.value,
                "threshold": h.threshold,
                "severity": h.severity,
                "audiences": list(h.audiences),
            }
            for h in hazards
        ],
        "audiences": by_audience,
        "message": llm_out["text"],
        "used_fallback": llm_out["used_fallback"],
    }
    saved_path: Path | None = None
    if save and hazards:
        saved_path = save_alert_record(payload, base_dir=ledger_dir)
    return {
        **payload,
        "saved_path": str(saved_path) if saved_path is not None else None,
    }
