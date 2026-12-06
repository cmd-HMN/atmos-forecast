from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from tools.common.llm import load_prompt
from tools.common.schemas import HazardAlert, WeatherReportRecord

REPORT_PROMPT_PATH = Path(__file__).resolve().parent / "prompts.md"


def load_report_prompt() -> str:
    return load_prompt(REPORT_PROMPT_PATH)


def build_fallback_report(
    forecast: dict[str, float],
    alerts: list[HazardAlert],
    trigger: str = "daily",
) -> WeatherReportRecord:
    now_iso = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    headline = (
        f"Lahore 24h Outlook: {len(alerts)} Active Hazard Alert(s)"
        if alerts
        else "Lahore 24h Outlook: Routine Conditions Expected"
    )
    lines = [
        f"# {headline}",
        "",
        f"*Issued {now_iso} ({trigger} fallback briefing)*",
        "",
        "## 24-Hour Forecast Summary",
    ]
    for metric, val in forecast.items():
        lines.append(f"- **{metric}**: `{val}`")
    if alerts:
        lines.extend(["", "## Active Hazard Alerts"])
        for alert in alerts:
            lines.append(
                f"- **[{alert.severity}] {alert.metric}**: `{alert.value}` (threshold `{alert.threshold}`)"
            )
    return WeatherReportRecord(
        time_utc=now_iso,
        trigger=trigger,
        headline=headline,
        markdown_body="\n".join(lines),
        alert_count=len(alerts),
        metrics_included=list(forecast.keys()),
    )


def generate_weather_report(
    forecast: dict[str, float],
    alerts: list[HazardAlert],
    trigger: str = "daily",
) -> WeatherReportRecord:
    # TODO: Use `load_report_prompt()` + `call_llm_with_fallback()` with `build_fallback_report()` as deterministic fallback.
    raise NotImplementedError(
        f"generate_weather_report pending LLM fallback wiring (trigger={trigger}, alerts={len(alerts)}, metrics={len(forecast)})"
    )


def save_weather_report(
    report: WeatherReportRecord,
    reports_dir: Path | None = None,
) -> Path:
    # TODO: Save markdown report under `reports/` and record metadata in Forecast Ledger.
    raise NotImplementedError(
        f"save_weather_report pending report sink & ledger (headline={report.headline}, dir={reports_dir})"
    )
