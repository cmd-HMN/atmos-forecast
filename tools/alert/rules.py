from __future__ import annotations

from pathlib import Path
from typing import Any

from atmos import load_yaml_config
from tools.common.schemas import HazardAlert

DEFAULT_HAZARD_THRESHOLDS: dict[str, list[tuple[str, float]]] = {
    "aqi": [("EMERGENCY", 301.0), ("WARNING", 201.0), ("ADVISORY", 151.0)],
    "temp": [("EMERGENCY", 45.0), ("WARNING", 40.0)],
    "humidity": [("ADVISORY", 85.0)],
    "uv_index": [("EMERGENCY", 11.0), ("WARNING", 8.0)],
    "wind_speed": [("WARNING", 14.0), ("ADVISORY", 10.8)],
    "rain_mm": [("WARNING", 7.6), ("ADVISORY", 2.5)],
}


def _resolve_thresholds(cfg: dict[str, Any]) -> dict[str, list[tuple[str, float]]]:
    custom = cfg.get("alerts", {})
    if not isinstance(custom, dict) or not custom:
        return DEFAULT_HAZARD_THRESHOLDS
    resolved: dict[str, list[tuple[str, float]]] = dict(DEFAULT_HAZARD_THRESHOLDS)
    for metric, levels in custom.items():
        if isinstance(levels, dict):
            parsed = sorted(
                [(str(sev).upper(), float(val)) for sev, val in levels.items()],
                key=lambda item: item[1],
                reverse=True,
            )
            if parsed:
                resolved[str(metric)] = parsed
    return resolved


def evaluate_forecast_hazards(
    forecast: dict[str, float],
    config_path: Path | None = None,
) -> list[HazardAlert]:
    cfg = load_yaml_config(config_path)
    thresholds = _resolve_thresholds(cfg)
    alerts: list[HazardAlert] = []
    for metric, levels in thresholds.items():
        if metric not in forecast:
            continue
        val = float(forecast[metric])
        for severity, limit in levels:
            if val >= limit:
                alerts.append(
                    HazardAlert(
                        metric=metric,
                        value=round(val, 2),
                        threshold=limit,
                        severity=severity,
                    )
                )
                break
    return alerts
