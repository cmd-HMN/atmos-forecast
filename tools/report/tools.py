from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from tools.common.ledger import save_report_record
from tools.common.llm import call_llm_with_fallback, load_prompt
from tools.common.schemas import HazardAlert, WeatherReportRecord

REPORT_PROMPT_PATH = Path(__file__).resolve().parent / "prompts.md"
DEFAULT_REPORTS_DIR = Path(__file__).resolve().parents[2] / "reports"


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
    llm_fn: Callable[[str], str] | None = None,
    ledger_dir: Path | None = None,
    log_call: bool = True,
) -> WeatherReportRecord:
    fallback = build_fallback_report(forecast, alerts, trigger=trigger)
    prompt = f"{load_report_prompt()}\n\n{fallback.markdown_body}"
    llm_out = call_llm_with_fallback(
        agent_name="report",
        prompt=prompt,
        fallback_text=fallback.markdown_body,
        llm_fn=llm_fn,
        ledger_dir=ledger_dir,
        log_call=log_call,
    )
    return WeatherReportRecord(
        time_utc=fallback.time_utc,
        trigger=trigger,
        headline=fallback.headline,
        markdown_body=str(llm_out["text"]),
        alert_count=fallback.alert_count,
        metrics_included=list(fallback.metrics_included),
    )


def save_weather_report(
    report: WeatherReportRecord,
    reports_dir: Path | None = None,
    ledger_dir: Path | None = None,
    save_to_ledger: bool = True,
) -> Path:
    out_dir = reports_dir or DEFAULT_REPORTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%SZ")
    out_path = out_dir / f"weather_report_{report.trigger}_{stamp}.md"
    content = report.markdown_body + "\n"
    out_path.write_text(content, encoding="utf-8")
    (out_dir / "latest.md").write_text(content, encoding="utf-8")
    if save_to_ledger:
        save_report_record(report, base_dir=ledger_dir)
    return out_path
