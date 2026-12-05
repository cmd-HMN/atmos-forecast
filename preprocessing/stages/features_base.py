import math
from pathlib import Path
from typing import Any

import polars as pl

from common.exceptions import DataMissingError, SchemaMismatchError


def add_wind_vectors(df: pl.DataFrame) -> pl.DataFrame:
    for req in ("wind_speed", "wind_deg"):
        if req not in df.columns:
            raise SchemaMismatchError(f"Missing required column '{req}' for wind vectors")
    rad = pl.col("wind_deg") * (math.pi / 180.0)
    return df.with_columns(
        (-pl.col("wind_speed") * rad.sin()).alias("wind_u"),
        (-pl.col("wind_speed") * rad.cos()).alias("wind_v"),
    )


def add_log1p_copies(df: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise SchemaMismatchError(f"Missing columns for log1p transform: {missing}")
    return df.with_columns([pl.col(c).clip(lower_bound=0.0).log1p().alias(f"{c}_log") for c in cols])


def add_cyclical_time_features(df: pl.DataFrame, time_col: str = "time") -> pl.DataFrame:
    if time_col not in df.columns:
        raise SchemaMismatchError(f"Missing required column '{time_col}'")
    hour = pl.col(time_col).dt.hour().cast(pl.Float64)
    month = pl.col(time_col).dt.month().cast(pl.Float64)
    h_a = 2.0 * math.pi * hour / 24.0
    m_a = 2.0 * math.pi * (month - 1.0) / 12.0
    return df.with_columns(
        h_a.sin().alias("hour_sin"),
        h_a.cos().alias("hour_cos"),
        m_a.sin().alias("month_sin"),
        m_a.cos().alias("month_cos"),
    ).with_columns(
        (pl.col("hour_sin") * pl.col("month_sin")).alias("hour_sin_x_month_sin"),
        (pl.col("hour_sin") * pl.col("month_cos")).alias("hour_sin_x_month_cos"),
        (pl.col("hour_cos") * pl.col("month_sin")).alias("hour_cos_x_month_sin"),
        (pl.col("hour_cos") * pl.col("month_cos")).alias("hour_cos_x_month_cos"),
    )


def add_aqi_band(df: pl.DataFrame) -> pl.DataFrame:
    if "aqi" not in df.columns:
        raise SchemaMismatchError("Missing required column 'aqi' for AQI band")
    band = (
        pl.when(pl.col("aqi") <= 50.0).then(pl.lit("Good"))
        .when(pl.col("aqi") <= 100.0).then(pl.lit("Moderate"))
        .when(pl.col("aqi") <= 150.0).then(pl.lit("USG"))
        .when(pl.col("aqi") <= 200.0).then(pl.lit("Unhealthy"))
        .when(pl.col("aqi") <= 300.0).then(pl.lit("Very Unhealthy"))
        .otherwise(pl.lit("Hazardous"))
    )
    return df.with_columns(band.alias("aqi_band"))


def add_wind_speed_anomaly(df: pl.DataFrame, window_hours: int = 720) -> pl.DataFrame:
    if "wind_speed" not in df.columns:
        raise SchemaMismatchError("Missing required column 'wind_speed' for anomaly")
    past_mean = pl.col("wind_speed").rolling_mean(window_size=window_hours, min_samples=1)
    return df.with_columns((pl.col("wind_speed") - past_mean).alias("wind_speed_anom_30d"))


def build_base_features(df: pl.DataFrame, cfg: dict[str, Any], log_cols: list[str] | None = None) -> pl.DataFrame:
    selected_logs = log_cols if log_cols is not None else list(cfg["features"]["log1p_cols"])
    anom_w = int(cfg["features"]["wind_anom_window_hours"])
    return (
        df.sort("time")
        .pipe(add_wind_vectors)
        .pipe(add_log1p_copies, cols=selected_logs)
        .pipe(add_cyclical_time_features)
        .pipe(add_aqi_band)
        .pipe(add_wind_speed_anomaly, window_hours=anom_w)
    )


def run_p2(root: Path, cfg: dict[str, Any], log_cols: list[str] | None = None) -> pl.DataFrame:
    proc_dir = root / cfg["paths"]["processed_dir"]
    clean_path = proc_dir / "clean_hourly.parquet"
    if not clean_path.is_file():
        raise DataMissingError(f"Missing {clean_path}; run stage p1 first")
    clean = pl.read_parquet(clean_path).sort("time")
    out = build_base_features(clean, cfg, log_cols=log_cols)
    null_cols = [c for c in out.columns if out[c].null_count() > 0]
    if null_cols:
        raise SchemaMismatchError(f"Unexpected nulls in features_base: {null_cols}")
    out.write_parquet(proc_dir / "features_base.parquet")
    return out
