import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import polars as pl
from scipy import stats

from common.exceptions import DataMissingError, SchemaMismatchError


def add_wind_vectors(df: pl.DataFrame) -> pl.DataFrame:
    for req in ("wind_speed", "wind_deg"):
        if req not in df.columns:
            raise SchemaMismatchError(
                f"Missing required column '{req}' for wind vectors"
            )
    rad = pl.col("wind_deg") * (math.pi / 180.0)
    return df.with_columns(
        (-pl.col("wind_speed") * rad.sin()).alias("wind_u"),
        (-pl.col("wind_speed") * rad.cos()).alias("wind_v"),
    )


def add_log1p_copies(df: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise SchemaMismatchError(f"Missing columns for log1p transform: {missing}")
    return df.with_columns(
        [pl.col(c).clip(lower_bound=0.0).log1p().alias(f"{c}_log") for c in cols]
    )


def fit_yeojohnson_lambdas(
    df: pl.DataFrame, cols: list[str], train_end_iso: str | None = None
) -> dict[str, float]:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise SchemaMismatchError(f"Missing columns for Yeo-Johnson fit: {missing}")
    sub = df
    if train_end_iso and "time" in df.columns:
        dt = datetime.fromisoformat(train_end_iso)
        cutoff = dt.astimezone(UTC) if dt.tzinfo else dt.replace(tzinfo=UTC)
        sliced = df.filter(pl.col("time") <= cutoff)
        if sliced.height > 10:
            sub = sliced
    lambdas: dict[str, float] = {}
    for col in cols:
        arr = sub[col].cast(pl.Float64).drop_nulls().to_numpy()
        lambdas[col] = (
            float(cast(Any, stats.yeojohnson_normmax(arr)))
            if len(arr) > 2 and float(arr.std()) > 0.0
            else 1.0
        )
    return lambdas


def yeojohnson_expr(col: str, lmbda: float) -> pl.Expr:
    x = pl.col(col).cast(pl.Float64)
    pos = x.log1p() if abs(lmbda) < 1e-8 else ((x + 1.0).pow(lmbda) - 1.0) / lmbda
    neg = (
        -(-x).log1p()
        if abs(lmbda - 2.0) < 1e-8
        else -((1.0 - x).pow(2.0 - lmbda) - 1.0) / (2.0 - lmbda)
    )
    return pl.when(x >= 0.0).then(pos).otherwise(neg).alias(f"{col}_yj")


def add_yeojohnson_copies(df: pl.DataFrame, lambdas: dict[str, float]) -> pl.DataFrame:
    missing = [c for c in lambdas if c not in df.columns]
    if missing:
        raise SchemaMismatchError(
            f"Missing columns for Yeo-Johnson transform: {missing}"
        )
    if not lambdas:
        return df
    return df.with_columns(
        [yeojohnson_expr(col, lmbda) for col, lmbda in lambdas.items()]
    )


def add_cyclical_time_features(
    df: pl.DataFrame, time_col: str = "time"
) -> pl.DataFrame:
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
        pl.when(pl.col("aqi") <= 50.0)
        .then(pl.lit("Good"))
        .when(pl.col("aqi") <= 100.0)
        .then(pl.lit("Moderate"))
        .when(pl.col("aqi") <= 150.0)
        .then(pl.lit("USG"))
        .when(pl.col("aqi") <= 200.0)
        .then(pl.lit("Unhealthy"))
        .when(pl.col("aqi") <= 300.0)
        .then(pl.lit("Very Unhealthy"))
        .otherwise(pl.lit("Hazardous"))
    )
    return df.with_columns(band.alias("aqi_band"))


def add_wind_speed_anomaly(df: pl.DataFrame, window_hours: int = 720) -> pl.DataFrame:
    if "wind_speed" not in df.columns:
        raise SchemaMismatchError("Missing required column 'wind_speed' for anomaly")
    past_mean = pl.col("wind_speed").rolling_mean(
        window_size=window_hours, min_samples=1
    )
    return df.with_columns(
        (pl.col("wind_speed") - past_mean).alias("wind_speed_anom_30d")
    )


def build_base_features(
    df: pl.DataFrame,
    cfg: dict[str, Any],
    log_cols: list[str] | None = None,
    skew_method: str | None = None,
    yj_lambdas: dict[str, float] | None = None,
) -> pl.DataFrame:
    method = skew_method or str(cfg["features"].get("skew_method", "log1p"))
    selected_logs = (
        log_cols if log_cols is not None else list(cfg["features"]["log1p_cols"])
    )
    anom_w = int(cfg["features"]["wind_anom_window_hours"])
    out = df.sort("time").pipe(add_wind_vectors)
    if method in ("log1p", "both"):
        out = add_log1p_copies(out, cols=selected_logs)
    if method in ("yeojohnson", "both"):
        yj_cols = list(
            cfg["features"].get(
                "yeojohnson_cols", [c for c in selected_logs if c != "rain_mm"]
            )
        )
        lambdas = (
            yj_lambdas
            if yj_lambdas is not None
            else fit_yeojohnson_lambdas(out, yj_cols, cfg["splits"].get("train_end"))
        )
        out = add_yeojohnson_copies(out, lambdas)
    return (
        out.pipe(add_cyclical_time_features)
        .pipe(add_aqi_band)
        .pipe(add_wind_speed_anomaly, window_hours=anom_w)
    )


def run_p2(
    root: Path,
    cfg: dict[str, Any],
    log_cols: list[str] | None = None,
    skew_method: str | None = None,
) -> pl.DataFrame:
    proc_dir = root / cfg["paths"]["processed_dir"]
    clean_path = proc_dir / "clean_hourly.parquet"
    if not clean_path.is_file():
        raise DataMissingError(f"Missing {clean_path}; run stage p1 first")
    clean = pl.read_parquet(clean_path).sort("time")
    method = skew_method or str(cfg["features"].get("skew_method", "log1p"))
    yj_lambdas: dict[str, float] | None = None
    if method in ("yeojohnson", "both"):
        yj_cols = list(cfg["features"].get("yeojohnson_cols", []))
        yj_lambdas = fit_yeojohnson_lambdas(
            clean, yj_cols, cfg["splits"].get("train_end")
        )
        (proc_dir / "yeojohnson_lambdas.json").write_text(
            json.dumps(yj_lambdas, indent=2), encoding="utf-8"
        )
    out = build_base_features(
        clean, cfg, log_cols=log_cols, skew_method=method, yj_lambdas=yj_lambdas
    )
    null_cols = [c for c in out.columns if out[c].null_count() > 0]
    if null_cols:
        raise SchemaMismatchError(f"Unexpected nulls in features_base: {null_cols}")
    out.write_parquet(proc_dir / "features_base.parquet")
    return out
