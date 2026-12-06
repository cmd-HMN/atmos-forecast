from typing import Any

import polars as pl

from eda.core.constants import (
    CONC,
    DEW_POINT_TOL,
    MAX_AQI,
    MAX_CLOUD_COVER,
    MAX_HUMIDITY,
    MAX_PRESSURE,
    MAX_RAIN_MM,
    MAX_SPEED,
    MAX_TEMP,
    MAX_UV,
    MAX_WIND_DEG,
    MIN_AQI,
    MIN_CLOUD_COVER,
    MIN_CONCENTRATION,
    MIN_HUMIDITY,
    MIN_PRESSURE,
    MIN_RADIATION,
    MIN_RAIN_MM,
    MIN_SPEED,
    MIN_TEMP,
    MIN_UV,
    MIN_WIND_DEG,
)


def audit_physical_bounds(df: pl.DataFrame) -> dict[str, int]:
    cols = set(df.columns)
    checks: dict[str, pl.Expr] = {}
    range_rules = {
        "temp": (MIN_TEMP, MAX_TEMP),
        "humidity": (MIN_HUMIDITY, MAX_HUMIDITY),
        "pressure": (MIN_PRESSURE, MAX_PRESSURE),
        "wind_speed": (MIN_SPEED, MAX_SPEED),
        "wind_deg": (MIN_WIND_DEG, MAX_WIND_DEG),
        "rain_mm": (MIN_RAIN_MM, MAX_RAIN_MM),
        "cloud_cover": (MIN_CLOUD_COVER, MAX_CLOUD_COVER),
        "uv_index": (MIN_UV, MAX_UV),
        "aqi": (MIN_AQI, MAX_AQI),
    }
    for col, (lo, hi) in range_rules.items():
        if col in cols:
            checks[f"{col}_out_of_range"] = (pl.col(col) < lo) | (pl.col(col) > hi)
    for col in CONC:
        if col in cols:
            checks[f"{col}_negative"] = pl.col(col) < MIN_CONCENTRATION
    if "shortwave_rad" in cols:
        checks["shortwave_rad_negative"] = pl.col("shortwave_rad") < MIN_RADIATION
    if {"is_day", "uv_index"} <= cols:
        checks["uv_nonzero_at_night"] = (pl.col("is_day") == 0) & (
            pl.col("uv_index") > 0
        )
    if {"wind_gust", "wind_speed"} <= cols:
        checks["wind_gust_lt_speed"] = pl.col("wind_gust") < pl.col("wind_speed")
    if {"dew_point", "temp"} <= cols:
        checks["dew_point_gt_temp"] = (
            pl.col("dew_point") > pl.col("temp") + DEW_POINT_TOL
        )

    violations: dict[str, int] = {}
    for name, expr in checks.items():
        count = df.filter(expr).height
        if count > 0:
            violations[name] = count
    return violations


def flag_spikes(
    df: pl.DataFrame,
    cols: list[str],
    window: int = 25,
    k: float = 8.0,
    time_col: str = "time",
) -> pl.DataFrame:
    out = df.sort(time_col)
    for col in cols:
        if col not in out.columns:
            continue
        med = pl.col(col).rolling_median(window, center=True, min_samples=1)
        dev = (pl.col(col) - med).abs()
        out = out.with_columns(dev.alias("_dev"))
        mad = pl.col("_dev").rolling_median(window, center=True, min_samples=1)
        out = out.with_columns(
            (pl.col("_dev") > k * 1.4826 * mad).and_(mad > 0).alias(f"{col}_spike")
        ).drop("_dev")
    return out


def spike_summary(
    df: pl.DataFrame, cols: list[str], window: int = 25, k: float = 8.0
) -> list[dict[str, Any]]:
    flagged = flag_spikes(df, cols, window=window, k=k)
    total = max(flagged.height, 1)
    rows: list[dict[str, Any]] = []
    for col in cols:
        scol = f"{col}_spike"
        if scol not in flagged.columns:
            continue
        f = pl.col(scol)
        iso = f & ~f.shift(1).fill_null(False) & ~f.shift(-1).fill_null(False)
        n_flag = int(flagged.select(f.sum()).item())
        n_iso = int(flagged.select(iso.sum()).item())
        rows.append(
            {
                "column": col,
                "flagged": n_flag,
                "pct": round(100.0 * n_flag / total, 3),
                "isolated": n_iso,
            }
        )
    return rows
