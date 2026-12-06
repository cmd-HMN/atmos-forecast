import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from common.exceptions import (
    DataMissingError,
    LeakageError,
    ParityError,
    SchemaMismatchError,
)
from preprocessing.stages.features_base import (
    build_base_features,
    fit_yeojohnson_lambdas,
)

PRIMARY_LAG_COLS: list[str] = ["aqi", "temp", "humidity", "uv_index", "wind_speed"]
DRIVER_LAG_COLS: list[str] = [
    "pm25",
    "wind_u",
    "wind_v",
    "pressure",
    "cloud_cover",
    "shortwave_rad",
    "o3",
    "pm10",
]
COMPACT_LAG_COLS: list[str] = ["no2", "co", "so2", "dust", "aod"]
DELTA_TARGET_COLS: list[str] = ["aqi", "temp", "humidity", "uv_index", "wind_speed"]
TARGET_COLS: list[str] = [
    "y_aqi",
    "y_temp",
    "y_humidity",
    "y_uv_index",
    "y_wind_speed",
    "y_wind_u",
    "y_wind_v",
    "y_raining",
    "y_rain_wet",
    "yd_aqi",
    "yd_temp",
    "yd_humidity",
    "yd_uv_index",
    "yd_wind_speed",
]


def compute_hours_since_rain(rain_mm: np.ndarray, threshold: float) -> np.ndarray:
    out = np.zeros(len(rain_mm), dtype=np.float64)
    counter = 0.0
    for idx, val in enumerate(rain_mm):
        counter = 0.0 if val >= threshold else counter + 1.0
        out[idx] = counter
    return out


def add_temporal_features(df: pl.DataFrame, cfg: dict[str, Any]) -> pl.DataFrame:
    lags_p = list(cfg["features"]["lags_primary"])
    lags_d = list(cfg["features"]["lags_driver"])
    lags_c = list(cfg["features"]["lags_compact"])
    roll_means = list(cfg["features"]["roll_mean_windows"])
    roll_std = int(cfg["features"]["roll_std_window"])
    rain_sums = list(cfg["features"]["rain_sum_windows"])
    rain_thr = float(cfg["bounds"]["rain_threshold_mm"])

    exprs: list[pl.Expr] = []
    for col in PRIMARY_LAG_COLS:
        if col not in df.columns:
            continue
        for lag in lags_p:
            exprs.append(pl.col(col).shift(lag).alias(f"{col}_lag_{lag}h"))
        for w in roll_means:
            exprs.append(
                pl.col(col).rolling_mean(window_size=w).alias(f"{col}_roll_mean_{w}h")
            )
        exprs.append(
            pl.col(col)
            .rolling_std(window_size=roll_std)
            .alias(f"{col}_roll_std_{roll_std}h")
        )
        exprs.append((pl.col(col) - pl.col(col).shift(1)).alias(f"{col}_diff_1h"))

    for col in DRIVER_LAG_COLS:
        if col not in df.columns:
            continue
        for lag in lags_d:
            exprs.append(pl.col(col).shift(lag).alias(f"{col}_lag_{lag}h"))
        exprs.append(
            pl.col(col).rolling_mean(window_size=24).alias(f"{col}_roll_mean_24h")
        )
        exprs.append((pl.col(col) - pl.col(col).shift(1)).alias(f"{col}_diff_1h"))

    for col in COMPACT_LAG_COLS:
        if col not in df.columns:
            continue
        for lag in lags_c:
            exprs.append(pl.col(col).shift(lag).alias(f"{col}_lag_{lag}h"))

    if "pressure" in df.columns:
        exprs.append(
            (pl.col("pressure") - pl.col("pressure").shift(3)).alias("pressure_diff_3h")
        )
    if "rain_mm" in df.columns:
        for w in rain_sums:
            exprs.append(
                pl.col("rain_mm")
                .rolling_sum(window_size=w)
                .alias(f"rain_mm_roll_sum_{w}h")
            )
        hsr = compute_hours_since_rain(df["rain_mm"].to_numpy(), rain_thr)
        return df.with_columns(*exprs, pl.Series("hours_since_last_rain", hsr))
    return df.with_columns(*exprs)


def add_targets(df: pl.DataFrame, cfg: dict[str, Any]) -> pl.DataFrame:
    h = int(cfg["time"]["horizon_hours"])
    rain_thr = float(cfg["bounds"]["rain_threshold_mm"])
    rain_future = pl.col("rain_mm").shift(-h)
    base_targets = [
        pl.col("aqi").shift(-h).alias("y_aqi"),
        pl.col("temp").shift(-h).alias("y_temp"),
        pl.col("humidity").shift(-h).alias("y_humidity"),
        pl.col("uv_index").shift(-h).alias("y_uv_index"),
        pl.col("wind_speed").shift(-h).alias("y_wind_speed"),
        pl.col("wind_u").shift(-h).alias("y_wind_u"),
        pl.col("wind_v").shift(-h).alias("y_wind_v"),
        pl.when(rain_future.is_not_null())
        .then((rain_future >= rain_thr).cast(pl.Int8))
        .otherwise(None)
        .alias("y_raining"),
        pl.when(rain_future >= rain_thr)
        .then(rain_future.log1p())
        .otherwise(None)
        .alias("y_rain_wet"),
    ]
    delta_targets = [
        (pl.col(c).shift(-h) - pl.col(c)).alias(f"yd_{c}") for c in DELTA_TARGET_COLS
    ]
    return df.with_columns(*base_targets, *delta_targets)


def build_features(
    df: pl.DataFrame,
    cfg: dict[str, Any],
    with_targets: bool = True,
    log_cols: list[str] | None = None,
    skew_method: str | None = None,
    yj_lambdas: dict[str, float] | None = None,
) -> pl.DataFrame:
    out = df.sort("time")
    if "wind_u" not in out.columns or "hour_sin" not in out.columns:
        out = build_base_features(
            out, cfg, log_cols=log_cols, skew_method=skew_method, yj_lambdas=yj_lambdas
        )
    out = add_temporal_features(out, cfg)
    if with_targets:
        out = add_targets(out, cfg)
    return out


def assert_no_leakage(
    df: pl.DataFrame,
    cfg: dict[str, Any],
    feature_names: list[str],
    target_names: list[str],
    cutoff_idx: int = 500,
    log_cols: list[str] | None = None,
    skew_method: str | None = None,
    yj_lambdas: dict[str, float] | None = None,
) -> None:
    sample = df.head(cutoff_idx + 100)
    active_skew = skew_method or str(cfg["features"].get("skew_method", "log1p"))
    effective_yj = yj_lambdas
    if effective_yj is None and active_skew in ("yeojohnson", "both"):
        yj_cols = list(cfg["features"].get("yeojohnson_cols", []))
        effective_yj = fit_yeojohnson_lambdas(sample.head(cutoff_idx + 1), yj_cols)
    orig = build_features(
        sample,
        cfg,
        with_targets=True,
        log_cols=log_cols,
        skew_method=active_skew,
        yj_lambdas=effective_yj,
    )
    num_cols = [
        c for c in sample.columns if c != "time" and sample.schema[c].is_numeric()
    ]
    perturbed = (
        sample.with_row_index("_idx")
        .with_columns(
            [
                pl.when(pl.col("_idx") > cutoff_idx)
                .then((pl.col(c).cast(pl.Float64) * 3.7) + 99.0)
                .otherwise(pl.col(c).cast(pl.Float64))
                .alias(c)
                for c in num_cols
            ]
        )
        .drop("_idx")
    )
    changed = build_features(
        perturbed,
        cfg,
        with_targets=True,
        log_cols=log_cols,
        skew_method=active_skew,
        yj_lambdas=effective_yj,
    )

    leaked = [
        col
        for col in feature_names
        if not np.allclose(
            orig.head(cutoff_idx + 1)[col].to_numpy(),
            changed.head(cutoff_idx + 1)[col].to_numpy(),
            rtol=0.0,
            atol=0.0,
            equal_nan=True,
        )
    ]
    if leaked:
        raise LeakageError(f"Temporal leakage detected in feature columns: {leaked}")
    reacting = [
        col
        for col in target_names
        if not np.allclose(
            orig.slice(cutoff_idx - 23, 24)[col].cast(pl.Float64).to_numpy(),
            changed.slice(cutoff_idx - 23, 24)[col].cast(pl.Float64).to_numpy(),
            rtol=0.0,
            atol=0.0,
            equal_nan=True,
        )
    ]
    if not reacting:
        raise LeakageError(
            "Expected forward targets y_/yd_ to react to future perturbation"
        )


def check_live_readiness(
    clean_df: pl.DataFrame,
    expected_features: list[str],
    cfg: dict[str, Any],
    log_cols: list[str] | None = None,
    skew_method: str | None = None,
    yj_lambdas: dict[str, float] | None = None,
) -> dict[str, Any]:
    live_feats = build_features(
        clean_df,
        cfg,
        with_targets=False,
        log_cols=log_cols,
        skew_method=skew_method,
        yj_lambdas=yj_lambdas,
    )
    live_cols = [c for c in live_feats.columns if c not in {"time", "aqi_band"}]
    latest = live_feats.tail(1)
    latest_time = latest["time"][0]
    forecast_time = latest_time + timedelta(hours=int(cfg["time"]["horizon_hours"]))
    null_latest = [c for c in live_cols if latest[c].null_count() > 0]
    min_ctx = int(cfg["time"]["min_live_context_hours"])
    tail_ctx = live_feats.tail(min_ctx + 1)
    steps = (
        tail_ctx.select((pl.col("time") - pl.col("time").shift(1)).dt.total_hours())
        .drop_nulls()["time"]
        .to_list()
    )
    checks = {
        "latest_hour_no_nulls": len(null_latest) == 0,
        "schema_matches_tab_raw": live_cols == expected_features,
        "continuous_72h_context": (tail_ctx.height >= min_ctx)
        and all(s == 1 for s in steps),
    }
    report = {
        "latest_issue_time_utc": str(latest_time),
        "forecast_time_utc": str(forecast_time),
        "checks": checks,
        "null_columns_at_latest": null_latest,
        "feature_count": len(live_cols),
        "overall_pass": all(checks.values()),
    }
    if not report["overall_pass"]:
        raise ParityError(f"Live prediction-readiness check failed: {report}")
    return report


def run_p3(
    root: Path,
    cfg: dict[str, Any],
    log_cols: list[str] | None = None,
    skew_method: str | None = None,
) -> dict[str, Any]:
    proc_dir = root / cfg["paths"]["processed_dir"]
    clean_path = proc_dir / "clean_hourly.parquet"
    base_path = proc_dir / "features_base.parquet"
    for p in (clean_path, base_path):
        if not p.is_file():
            raise DataMissingError(f"Missing {p}; run stages p1 and p2 first")

    yj_path = proc_dir / "yeojohnson_lambdas.json"
    yj_lambdas = (
        json.loads(yj_path.read_text(encoding="utf-8")) if yj_path.is_file() else None
    )
    clean_df = pl.read_parquet(clean_path).sort("time")
    base_df = pl.read_parquet(base_path).sort("time")
    tabular = build_features(
        base_df,
        cfg,
        with_targets=True,
        log_cols=log_cols,
        skew_method=skew_method,
        yj_lambdas=yj_lambdas,
    )
    feature_cols = [
        c
        for c in tabular.columns
        if c not in {"time", "aqi_band"} and c not in set(TARGET_COLS)
    ]
    if len(feature_cols) > 165:
        raise SchemaMismatchError(
            f"Feature count {len(feature_cols)} exceeds compact ceiling (~165)"
        )

    assert_no_leakage(
        clean_df,
        cfg,
        feature_cols,
        TARGET_COLS,
        log_cols=log_cols,
        skew_method=skew_method,
        yj_lambdas=yj_lambdas,
    )
    readiness = check_live_readiness(
        clean_df,
        feature_cols,
        cfg,
        log_cols=log_cols,
        skew_method=skew_method,
        yj_lambdas=yj_lambdas,
    )
    tabular.write_parquet(proc_dir / "tabular_full.parquet")

    manifest_path = proc_dir / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else {}
    )
    manifest["feature_cols"] = feature_cols
    manifest["target_cols"] = TARGET_COLS
    manifest["live_readiness"] = readiness
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"tabular": tabular, "feature_cols": feature_cols, "readiness": readiness}
