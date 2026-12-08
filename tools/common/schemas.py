from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ForecastRecord:
    issue_time_utc: str
    forecast_time_utc: str
    metric: str
    forecast: float
    model_key: str


@dataclass(frozen=True)
class HazardAlert:
    metric: str
    value: float
    threshold: float
    severity: str
    audiences: tuple[str, ...] = (
        "general_public",
        "sensitive_groups",
        "outdoor_workers",
    )


@dataclass(frozen=True)
class DriftEvent:
    time_utc: str
    metric: str
    drift_type: str
    score: float
    threshold: float
    action_taken: str


@dataclass(frozen=True)
class AgentCallRecord:
    time_utc: str
    agent_name: str
    provider: str
    prompt: str
    response: str
    latency_ms: float
    status: str
    error: str = ""


@dataclass(frozen=True)
class WeatherReportRecord:
    time_utc: str
    trigger: str
    headline: str
    markdown_body: str
    alert_count: int = 0
    metrics_included: list[str] = field(default_factory=list)
