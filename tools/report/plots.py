from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

_PLOT_SPECS: tuple[tuple[str, str, str, str, float | None], ...] = (
    ("y_aqi", "Air Quality Index (US AQI)", "AQI", "#d95f02", 201.0),
    ("y_temp", "Temperature (°C)", "°C", "#e7298a", 40.0),
    ("y_humidity", "Relative Humidity (%)", "%", "#1b9e77", 85.0),
    ("y_uv_index", "UV Index", "UV", "#7570b3", 8.0),
    ("y_wind_speed", "Wind Speed (m/s)", "m/s", "#386cb0", 11.0),
    ("y_rain_wet_mm", "Precipitation (mm)", "mm", "#66a61e", 10.0),
)


def _short_hour(iso_ts: str) -> str:
    dt = datetime.fromisoformat(iso_ts)
    return dt.strftime("%H:%M")


def plot_24h_forecast(
    hourly: Sequence[dict[str, Any]],
    output_path: Path,
) -> Path | None:
    if not hourly:
        return None

    labels = [_short_hour(str(item["forecast_time_utc"])) for item in hourly]
    x_idx = list(range(len(labels)))

    fig, axes = plt.subplots(2, 3, figsize=(14, 7), dpi=140)
    fig.suptitle("Lahore 24-Hour Hourly Forecast (UTC)", fontsize=13, fontweight="bold")

    for ax, (key, title, ylabel, color, warn_thr) in zip(
        axes.flat, _PLOT_SPECS, strict=True
    ):
        vals: list[float] = []
        for item in hourly:
            preds = item.get("predictions", {})
            val = float(preds.get(key, 0.0))
            if key == "y_rain_wet_mm" and float(preds.get("y_raining", 1.0)) < 0.5:
                val = 0.0
            vals.append(val)

        if key == "y_rain_wet_mm":
            ax.bar(x_idx, vals, color=color, alpha=0.85, width=0.7)
        else:
            ax.plot(x_idx, vals, color=color, linewidth=2.0, marker="o", markersize=3)
            ax.fill_between(x_idx, vals, color=color, alpha=0.12)

        if warn_thr is not None:
            ax.axhline(
                warn_thr,
                color="#b2182b",
                linestyle="--",
                linewidth=1.0,
                alpha=0.75,
                label=f"Threshold ({warn_thr:g})",
            )
            ax.legend(loc="upper right", fontsize=7.5, frameon=False)

        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=8.5)
        step = max(1, len(labels) // 6)
        ax.set_xticks(x_idx[::step])
        ax.set_xticklabels(labels[::step], rotation=35, ha="right", fontsize=8)
        ax.grid(True, linestyle=":", alpha=0.4)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path
