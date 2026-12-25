from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tools.alert.rules import evaluate_forecast_hazards
from tools.common.ledger import save_alert_record
from tools.common.llm import load_prompt
from tools.common.schemas import HazardAlert

ALERT_PROMPT_PATH = Path(__file__).resolve().parent / "prompts.md"

_AUDIENCE_LABELS: dict[str, str] = {
    "general_public": "General public",
    "sensitive_groups": "Sensitive groups",
    "outdoor_workers": "Outdoor workers",
}

# Deterministic, rule-based guidance keyed by the hazard metric.
_METRIC_GUIDANCE: dict[str, dict[str, str]] = {
    "aqi": {
        "general_public": "Limit prolonged outdoor activity and keep windows closed while air quality is poor.",
        "sensitive_groups": "Avoid outdoor exertion, wear an N95 mask outdoors, and use indoor air filtration.",
        "outdoor_workers": "Reduce heavy outdoor work, use N95/PPE, and take breaks in filtered indoor areas.",
    },
    "temp": {
        "general_public": "Stay hydrated, avoid direct sun during peak heat, and check on vulnerable neighbours.",
        "sensitive_groups": "Avoid heat exposure, stay in cool indoor spaces, and seek medical help for heat illness.",
        "outdoor_workers": "Schedule heavy work for cooler hours, take shaded water breaks, and watch for heat stress.",
    },
    "humidity": {
        "general_public": "Stay cool and hydrated; high humidity reduces the body's ability to shed heat.",
        "sensitive_groups": "Limit exertion in humid conditions and keep respiratory medication accessible.",
        "outdoor_workers": "Increase hydration breaks, use breathable clothing, and avoid prolonged heavy exertion.",
    },
    "uv_index": {
        "general_public": "Use sunscreen, wear a hat, and seek shade during midday hours.",
        "sensitive_groups": "Avoid direct sun during peak UV hours and cover exposed skin outdoors.",
        "outdoor_workers": "Use sun protection, schedule work outside peak UV hours, and keep water available.",
    },
    "wind_speed": {
        "general_public": "Secure loose outdoor items and avoid unnecessary travel during strong gusts.",
        "sensitive_groups": "Stay indoors if windy conditions trigger respiratory symptoms and keep medication nearby.",
        "outdoor_workers": "Avoid work at height, secure equipment, and follow site wind-safety limits.",
    },
    "rain_mm": {
        "general_public": "Avoid low-lying and flooded areas; allow extra travel time and carry rain protection.",
        "sensitive_groups": "Keep medications and emergency contacts ready and avoid wading through floodwater.",
        "outdoor_workers": "Check route and site drainage, use wet-weather PPE, and pause work near flood risk.",
    },
}


def load_alert_prompt() -> str:
    return load_prompt(ALERT_PROMPT_PATH)


def check_hazards(
    forecast: dict[str, float],
    config_path: Path | None = None,
) -> list[HazardAlert]:
    return evaluate_forecast_hazards(forecast, config_path=config_path)


def _format_deterministic_alert(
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
        guidance = _METRIC_GUIDANCE.get(hazard.metric, {})
        for audience in hazard.audiences:
            text = guidance.get(audience)
            if text:
                audience_msgs.setdefault(audience, []).append(text)
            else:
                audience_msgs.setdefault(audience, []).append(msg)
    if audience_msgs:
        lines.extend(["", "Audience guidance:"])
        for audience, messages in audience_msgs.items():
            label = _AUDIENCE_LABELS.get(audience, audience.replace("_", " ").title())
            lines.append(f"- {label}: {' '.join(messages)}")
    if forecast:
        summary = ", ".join(f"{k}={v:.2f}" for k, v in sorted(forecast.items()))
        lines.append(f"\nForecast snapshot: {summary}")
    return "\n".join(lines), audience_msgs


def draft_audience_alerts(
    hazards: list[HazardAlert],
    forecast: dict[str, float],
    ledger_dir: Path | None = None,
    save: bool = True,
) -> dict[str, Any]:
    message, by_audience = _format_deterministic_alert(hazards, forecast)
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
        "message": message,
    }
    saved_path: Path | None = None
    if save and hazards:
        saved_path = save_alert_record(payload, base_dir=ledger_dir)
    return {
        **payload,
        "saved_path": str(saved_path) if saved_path is not None else None,
    }
