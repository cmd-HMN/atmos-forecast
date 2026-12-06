from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from eda.analysis.distributions import (
    aqi_band_summary,
    log1p_skew_comparison,
    monthly_rain_rate,
)
from eda.analysis.quality import audit_physical_bounds, spike_summary
from eda.analysis.relationships import near_duplicate_pairs, split_drift_summary
from eda.analysis.temporal import (
    diurnal_and_seasonal_summary,
    lag_autocorr_summary,
    yoy_smog_summary,
)
from eda.cli.parser import build_parser
from eda.plots.charts import plot_log1p_distributions, plot_spikes_overview


def _sample_eda_df(n: int = 400) -> pl.DataFrame:
    rng = np.random.default_rng(7)
    start = datetime(2024, 1, 1, 0, 0)
    times = [start + timedelta(hours=i) for i in range(n)]
    temp = 20.0 + 5.0 * np.sin(np.arange(n) * 2.0 * np.pi / 24.0)
    aqi = 120.0 + 30.0 * np.cos(np.arange(n) * 2.0 * np.pi / 24.0) + rng.normal(0, 5, n)
    rain = np.where(np.arange(n) % 20 == 0, 1.5, 0.0)
    return pl.DataFrame(
        {
            "time": times,
            "temp": temp,
            "feels_like": temp + 0.01,
            "aqi": aqi,
            "pm25": np.clip(aqi * 0.5, 1.0, None),
            "o3": np.where(np.arange(n) == 5, -2.0, 40.0),
            "wind_speed": np.clip(2.0 + rng.normal(0, 0.4, n), 0.1, None),
            "wind_gust": np.clip(3.0 + rng.normal(0, 0.4, n), 0.1, None),
            "rain_mm": rain,
            "is_day": [1 if 6 <= t.hour <= 18 else 0 for t in times],
            "uv_index": [
                2.0 if t.hour == 2 else (5.0 if 6 <= t.hour <= 18 else 0.0)
                for t in times
            ],
        }
    )


def test_audit_physical_bounds__flags_negative_o3_and_night_uv() -> None:
    df = _sample_eda_df()
    violations = audit_physical_bounds(df)
    assert violations["o3_negative"] == 1
    assert violations["uv_nonzero_at_night"] > 0


def test_spike_summary__returns_expected_structure() -> None:
    df = _sample_eda_df()
    rows = spike_summary(df, ["aqi", "temp"])
    assert len(rows) == 2
    assert all("flagged" in r and "pct" in r for r in rows)


def test_distributions_and_bands__compute_cleanly() -> None:
    df = _sample_eda_df()
    skew = log1p_skew_comparison(df, ["pm25", "rain_mm"])
    assert len(skew) == 2
    bands = aqi_band_summary(df)
    assert sum(int(b["hours"]) for b in bands) == df.height
    rain = monthly_rain_rate(df)
    assert len(rain) >= 1


def test_temporal_and_relationships__detect_near_duplicates_and_drift() -> None:
    df = _sample_eda_df(400)
    temp_rows = diurnal_and_seasonal_summary(df, ["aqi", "temp"])
    assert len(temp_rows) == 2
    acf = lag_autocorr_summary(df, ["temp"], lags=(1, 24))
    assert float(acf[0]["acf_24h"]) > 0.9
    smog = yoy_smog_summary(df, "aqi")
    assert len(smog) >= 1
    dups = near_duplicate_pairs(df, ["temp", "feels_like", "aqi"], threshold=0.95)
    assert any({d["col_a"], d["col_b"]} == {"temp", "feels_like"} for d in dups)
    drift = split_drift_summary(df, ["aqi", "temp"])
    assert len(drift) == 2


def test_eda_plots__write_png_files(tmp_path: Path) -> None:
    df = _sample_eda_df(200)
    p1 = plot_log1p_distributions(df, ["pm25", "rain_mm"], tmp_path / "dist.png")
    p2 = plot_spikes_overview(df, ["aqi", "temp"], tmp_path / "spikes.png")
    assert p1.is_file() and p1.stat().st_size > 0
    assert p2.is_file() and p2.stat().st_size > 0


def test_audit_physical_bounds__respects_config_bounds() -> None:
    df = _sample_eda_df(10)
    custom_bounds = {"temp": [0.0, 10.0], "aqi": [0.0, 50.0]}
    violations = audit_physical_bounds(df, bounds=custom_bounds)
    assert violations.get("temp_out_of_range", 0) == 10
    assert violations.get("aqi_out_of_range", 0) == 10


def test_eda_cli_parser__parses_flags() -> None:
    args = build_parser().parse_args(
        [
            "--config",
            "sample.config.yaml",
            "--cols",
            "aqi",
            "temp",
            "--skip-plots",
            "--no-readme",
            "--norich",
        ]
    )
    assert args.config == Path("sample.config.yaml")
    assert args.cols == ["aqi", "temp"]
    assert args.skip_plots is True
    assert args.no_readme is True
    assert args.norich is True
