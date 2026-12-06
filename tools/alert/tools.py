from __future__ import annotations

from pathlib import Path
from typing import Any

from tools.alert.rules import evaluate_forecast_hazards
from tools.common.llm import load_prompt
from tools.common.schemas import HazardAlert

ALERT_PROMPT_PATH = Path(__file__).resolve().parent / "prompts.md"


def load_alert_prompt() -> str:
    return load_prompt(ALERT_PROMPT_PATH)


def check_hazards(
    forecast: dict[str, float],
    config_path: Path | None = None,
) -> list[HazardAlert]:
    return evaluate_forecast_hazards(forecast, config_path=config_path)


def draft_audience_alerts(
    hazards: list[HazardAlert],
    forecast: dict[str, float],
) -> dict[str, Any]:
    # TODO: Use `load_alert_prompt()` + `call_llm_with_fallback()` (Groq + deterministic fallback) and save via `save_alert_record()`.
    raise NotImplementedError(
        f"draft_audience_alerts pending LLM fallback & ledger ({len(hazards)} hazards, {len(forecast)} metrics)"
    )
