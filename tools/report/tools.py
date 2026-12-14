from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tools.common.ledger import save_report_record
from tools.common.llm import call_llm_with_fallback, load_prompt
from tools.common.schemas import HazardAlert, WeatherReportRecord
from tools.report.plots import plot_24h_forecast

REPORT_PROMPT_PATH = Path(__file__).resolve().parent / "prompts.md"
DEFAULT_REPORTS_DIR = Path(__file__).resolve().parents[2] / "reports"


def load_report_prompt() -> str:
    return load_prompt(REPORT_PROMPT_PATH)


_METRIC_UNITS: dict[str, str] = {
    "aqi": "US AQI",
    "temp": "°C",
    "humidity": "%",
    "uv_index": "UV",
    "wind_speed": "m/s",
    "rain_mm": "mm",
}

_HOURLY_SUMMARY_KEYS: tuple[tuple[str, str, str], ...] = (
    ("y_aqi", "aqi", "US AQI"),
    ("y_temp", "temp", "°C"),
    ("y_humidity", "humidity", "%"),
    ("y_uv_index", "uv_index", "UV"),
    ("y_wind_speed", "wind_speed", "m/s"),
    ("y_rain_wet_mm", "rain_mm", "mm"),
)


def _format_hourly_range_summary(hourly: Sequence[dict[str, Any]]) -> list[str]:
    lines = ["", "## 24-Hour Min / Max Range"]
    for pred_key, label, unit in _HOURLY_SUMMARY_KEYS:
        vals: list[float] = []
        for item in hourly:
            preds = item.get("predictions", {})
            val = float(preds.get(pred_key, 0.0))
            if pred_key == "y_rain_wet_mm" and float(preds.get("y_raining", 1.0)) < 0.5:
                val = 0.0
            vals.append(val)
        if not vals:
            continue
        lines.append(
            f"- **{label}** ({unit}): min `{min(vals):.2f}`, max `{max(vals):.2f}`, latest `{vals[-1]:.2f}`"
        )
    return lines


def build_fallback_report(
    forecast: dict[str, float],
    alerts: list[HazardAlert],
    trigger: str = "daily",
    hourly: Sequence[dict[str, Any]] | None = None,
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
        unit = _METRIC_UNITS.get(metric, "")
        suffix = f" {unit}" if unit else ""
        lines.append(f"- **{metric}**: `{val}`{suffix}")
    if hourly:
        lines.extend(_format_hourly_range_summary(hourly))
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
    hourly: Sequence[dict[str, Any]] | None = None,
) -> WeatherReportRecord:
    fallback = build_fallback_report(
        forecast,
        alerts,
        trigger=trigger,
        hourly=hourly,
    )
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


def _format_hourly_table(hourly: Sequence[dict[str, Any]]) -> str:
    lines = [
        "",
        "## 24-Hour Hourly Forecast (UTC)",
        "",
        "![24-Hour Forecast](latest_forecast.png)",
        "",
        "| Forecast Time (UTC) | AQI | Temp (°C) | Humidity (%) | UV | Wind (m/s) | Rain (mm) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in hourly:
        p = item.get("predictions", {})
        rain = (
            0.0
            if float(p.get("y_raining", 1.0)) < 0.5
            else float(p.get("y_rain_wet_mm", 0.0))
        )
        lines.append(
            f"| `{item['forecast_time_utc']}` "
            f"| {float(p.get('y_aqi', 0.0)):.1f} "
            f"| {float(p.get('y_temp', 0.0)):.1f} "
            f"| {float(p.get('y_humidity', 0.0)):.1f} "
            f"| {float(p.get('y_uv_index', 0.0)):.2f} "
            f"| {float(p.get('y_wind_speed', 0.0)):.2f} "
            f"| {rain:.2f} |"
        )
    return "\n".join(lines)


def save_weather_report(
    report: WeatherReportRecord,
    reports_dir: Path | None = None,
    ledger_dir: Path | None = None,
    save_to_ledger: bool = True,
    hourly: Sequence[dict[str, Any]] | None = None,
) -> Path:
    out_dir = reports_dir or DEFAULT_REPORTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    body = report.markdown_body
    if hourly:
        plot_24h_forecast(hourly, out_dir / "latest_forecast.png")
        body = f"{body}\n{_format_hourly_table(hourly)}"

    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%SZ")
    out_path = out_dir / f"weather_report_{report.trigger}_{stamp}.md"
    content = body + "\n"
    out_path.write_text(content, encoding="utf-8")
    (out_dir / "README.md").write_text(content, encoding="utf-8")
    if save_to_ledger:
        save_report_record(report, base_dir=ledger_dir)
    return out_path
