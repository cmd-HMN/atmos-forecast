from typing import Any, cast

import numpy as np
import polars as pl
from scipy import stats

from eda.core.constants import RAIN_THRESHOLD


def summarize_distributions(df: pl.DataFrame, cols: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for col in cols:
        if col not in df.columns or not df.schema[col].is_numeric():
            continue
        s = df[col].cast(pl.Float64).drop_nulls()
        if s.is_empty():
            continue
        arr = s.to_numpy()
        rows.append(
            {
                "column": col,
                "skew": round(float(s.skew() or 0.0), 3),
                "kurtosis": round(float(s.kurtosis() or 0.0), 3),
                "p1": round(float(np.quantile(arr, 0.01)), 2),
                "p5": round(float(np.quantile(arr, 0.05)), 2),
                "p50": round(float(np.median(arr)), 2),
                "p95": round(float(np.quantile(arr, 0.95)), 2),
                "p99": round(float(np.quantile(arr, 0.99)), 2),
                "max": round(float(np.max(arr)), 2),
            }
        )
    return rows


def log1p_skew_comparison(df: pl.DataFrame, cols: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for col in cols:
        if col not in df.columns:
            continue
        raw = df[col].cast(pl.Float64).drop_nulls()
        arr = raw.to_numpy()
        logged = raw.clip(lower_bound=0.0).log1p()
        if len(arr) > 2 and float(np.std(arr)) > 0.0:
            lmbda = float(cast(Any, stats.yeojohnson_normmax(arr)))
            yj_vals = stats.yeojohnson(arr, lmbda=lmbda)
            skew_yj = round(float(stats.skew(yj_vals)), 3)
        else:
            lmbda = 1.0
            skew_yj = round(float(raw.skew() or 0.0), 3)
        rows.append(
            {
                "column": col,
                "skew_before": round(float(raw.skew() or 0.0), 3),
                "yj_lambda": round(lmbda, 4),
                "skew_after_yj": skew_yj,
                "skew_after": round(float(logged.skew() or 0.0), 3),
            }
        )
    return rows


def aqi_band_summary(df: pl.DataFrame) -> list[dict[str, Any]]:
    if "aqi" not in df.columns:
        return []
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
        .alias("band")
    )
    total = max(df.height, 1)
    grouped = df.select(band).group_by("band").len().sort("len", descending=True)
    return [
        {
            "band": str(r["band"]),
            "hours": int(r["len"]),
            "pct": round(100.0 * int(r["len"]) / total, 2),
        }
        for r in grouped.iter_rows(named=True)
    ]


def monthly_rain_rate(
    df: pl.DataFrame,
    time_col: str = "time",
    rain_threshold: float = RAIN_THRESHOLD,
) -> list[dict[str, Any]]:
    if "rain_mm" not in df.columns or time_col not in df.columns:
        return []
    grouped = (
        df.with_columns(
            pl.col(time_col).dt.month().alias("month"),
            (pl.col("rain_mm") >= rain_threshold).cast(pl.Float64).alias("wet"),
        )
        .group_by("month")
        .agg(
            (pl.col("wet").mean() * 100.0).alias("wet_pct"),
            pl.col("rain_mm")
            .filter(pl.col("rain_mm") >= rain_threshold)
            .median()
            .alias("wet_median_mm"),
        )
        .sort("month")
    )
    return [
        {
            "month": int(r["month"]),
            "wet_pct": round(float(r["wet_pct"] or 0.0), 2),
            "wet_median_mm": round(float(r["wet_median_mm"] or 0.0), 2),
        }
        for r in grouped.iter_rows(named=True)
    ]
