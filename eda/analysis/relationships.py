from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

import numpy as np
import polars as pl
from scipy import stats

_TARGET_TO_ACTUAL_COL: dict[str, str] = {
    "y_aqi": "aqi",
    "y_temp": "temp",
    "y_humidity": "humidity",
    "y_uv_index": "uv_index",
    "y_wind_speed": "wind_speed",
    "y_wind_u": "wind_u",
    "y_wind_v": "wind_v",
    "y_rain_wet_mm": "rain_mm",
    "y_raining": "rain_mm",
}


def near_duplicate_pairs(
    df: pl.DataFrame, cols: list[str], threshold: float = 0.95
) -> list[dict[str, Any]]:
    valid = [c for c in cols if c in df.columns and df.schema[c].is_numeric()]
    if len(valid) < 2:
        return []
    sub = df.select(valid).drop_nulls()
    if sub.height < 2:
        return []
    mat = sub.to_numpy().astype(np.float64)
    keep = np.std(mat, axis=0) > 0.0
    valid = [c for c, ok in zip(valid, keep) if ok]
    if len(valid) < 2:
        return []
    corr = np.asarray(np.corrcoef(mat[:, keep], rowvar=False), dtype=np.float64)
    pairs: list[dict[str, Any]] = []
    for i in range(len(valid)):
        for j in range(i + 1, len(valid)):
            val = float(corr[i, j])
            if np.isfinite(val) and abs(val) >= threshold:
                pairs.append(
                    {"col_a": valid[i], "col_b": valid[j], "pearson_r": round(val, 4)}
                )
    pairs.sort(key=lambda r: abs(float(r["pearson_r"])), reverse=True)
    return pairs


def compute_psi(base: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(base, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    b_hist, _ = np.histogram(base, bins=edges)
    c_hist, _ = np.histogram(current, bins=edges)
    b_pct = np.clip(b_hist / max(len(base), 1), 1e-6, None)
    c_pct = np.clip(c_hist / max(len(current), 1), 1e-6, None)
    return float(np.sum((c_pct - b_pct) * np.log(c_pct / b_pct)))


def split_drift_summary(
    df: pl.DataFrame, cols: list[str], time_col: str = "time"
) -> list[dict[str, Any]]:
    ordered = df.sort(time_col)
    n = ordered.height
    if n < 300:
        return []
    tr = ordered.head(int(n * 0.55))
    va = ordered.slice(int(n * 0.55), int(n * 0.22))
    te = ordered.tail(n - int(n * 0.77))
    rows: list[dict[str, Any]] = []
    for col in cols:
        if col not in ordered.columns or not ordered.schema[col].is_numeric():
            continue
        a = tr[col].cast(pl.Float64).drop_nulls().to_numpy()
        b = va[col].cast(pl.Float64).drop_nulls().to_numpy()
        c = te[col].cast(pl.Float64).drop_nulls().to_numpy()
        if len(a) < 10 or len(b) < 10 or len(c) < 10:
            continue
        psi_val = compute_psi(a, b)
        psi_test = compute_psi(a, c)
        ks_res: Any = stats.ks_2samp(a, c)
        ks_test = float(ks_res.statistic)
        status = "DRIFT" if psi_test >= 0.2 else ("WATCH" if psi_test >= 0.1 else "OK")
        rows.append(
            {
                "column": col,
                "psi_val": round(psi_val, 4),
                "psi_test": round(psi_test, 4),
                "ks_test": round(ks_test, 4),
                "status": status,
            }
        )
    return rows


def leakage_audit_table() -> list[dict[str, str]]:
    return [
        {
            "target": "aqi",
            "banned_features": "pm25, pm10, no2, co, so2, o3, dust, aod",
            "reason": "US AQI is directly computed from pollutant concentrations",
            "rule": "Allowed at <= t; banned at t+24",
        },
        {
            "target": "temp",
            "banned_features": "feels_like, dew_point",
            "reason": "Formula clones of temperature and humidity",
            "rule": "feels_like dropped; dew_point <= t only",
        },
        {
            "target": "humidity",
            "banned_features": "feels_like, dew_point",
            "reason": "Thermodynamic functions of relative humidity",
            "rule": "feels_like dropped; dew_point <= t only",
        },
        {
            "target": "uv_index",
            "banned_features": "uv_clear_sky, shortwave_rad",
            "reason": "Clear-sky UV and solar irradiance directly scale UV",
            "rule": "uv_clear_sky dropped; shortwave_rad <= t only",
        },
        {
            "target": "wind_speed",
            "banned_features": "wind_gust, feels_like",
            "reason": "Wind gust bounds speed; apparent temp uses wind chill",
            "rule": "feels_like dropped; wind_gust <= t only",
        },
        {
            "target": "raining",
            "banned_features": "rain_mm, weather_code, rain_prob",
            "reason": "raining is defined as rain_mm >= 0.1; weather_code encodes rain",
            "rule": "weather_code & rain_prob dropped; rain_mm <= t only",
        },
        {
            "target": "rain_mm",
            "banned_features": "raining, weather_code, rain_prob",
            "reason": "Direct binary/categorical encoding of precipitation",
            "rule": "weather_code & rain_prob dropped; raining <= t only",
        },
    ]


def _normalize_utc_key(value: Any) -> str:
    if isinstance(value, datetime):
        dt = (
            value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
        )
    else:
        text = str(value).strip().replace("Z", "+00:00")
        dt = datetime.fromisoformat(text)
        dt = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    return dt.replace(minute=0, second=0, microsecond=0).isoformat()


def check_data_drift(
    reference_df: pl.DataFrame,
    current_df: pl.DataFrame,
    cols: Sequence[str],
    psi_threshold: float = 0.2,
    watch_threshold: float = 0.1,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for col in cols:
        if col not in reference_df.columns or col not in current_df.columns:
            continue
        if not (
            reference_df.schema[col].is_numeric()
            and current_df.schema[col].is_numeric()
        ):
            continue
        ref = reference_df[col].cast(pl.Float64).drop_nulls().to_numpy()
        cur = current_df[col].cast(pl.Float64).drop_nulls().to_numpy()
        if len(ref) < 10 or len(cur) < 10:
            continue
        psi_val = compute_psi(ref, cur)
        ks_res: Any = stats.ks_2samp(ref, cur)
        ks_stat = float(ks_res.statistic)
        if psi_val >= psi_threshold:
            status = "DRIFT"
        elif psi_val >= watch_threshold:
            status = "WATCH"
        else:
            status = "OK"
        rows.append(
            {
                "column": col,
                "psi": round(psi_val, 4),
                "ks": round(ks_stat, 4),
                "n_ref": len(ref),
                "n_cur": len(cur),
                "status": status,
            }
        )
    drifted_columns = [row["column"] for row in rows if row["status"] == "DRIFT"]
    return {
        "drifted": bool(drifted_columns),
        "psi_threshold": float(psi_threshold),
        "drifted_columns": drifted_columns,
        "rows": rows,
    }


def check_model_drift(
    matured_forecasts: Sequence[Mapping[str, Any]],
    actuals_df: pl.DataFrame,
    baseline_rmse: Mapping[str, float],
    ratio_threshold: float = 1.35,
    time_col: str = "time",
    min_samples: int = 1,
) -> dict[str, Any]:
    if (
        not matured_forecasts
        or actuals_df.height == 0
        or time_col not in actuals_df.columns
    ):
        return {
            "drifted": False,
            "ratio_threshold": float(ratio_threshold),
            "drifted_metrics": [],
            "rows": [],
        }

    actuals_by_time: dict[str, dict[str, Any]] = {}
    for row in actuals_df.to_dicts():
        actuals_by_time[_normalize_utc_key(row[time_col])] = row

    pairs_by_metric: dict[str, list[tuple[float, float]]] = {}
    for rec in matured_forecasts:
        metric = str(rec.get("metric", ""))
        if not metric:
            continue
        actual_col = _TARGET_TO_ACTUAL_COL.get(metric, metric)
        time_key = _normalize_utc_key(rec["forecast_time_utc"])
        actual_row = actuals_by_time.get(time_key)
        if actual_row is None or actual_col not in actual_row:
            continue
        raw_actual = actual_row[actual_col]
        if raw_actual is None:
            continue
        y_true = (
            float(float(raw_actual) >= 0.1)
            if metric == "y_raining"
            else float(raw_actual)
        )
        y_pred = float(rec["forecast"])
        if np.isfinite(y_true) and np.isfinite(y_pred):
            pairs_by_metric.setdefault(metric, []).append((y_true, y_pred))

    rows: list[dict[str, Any]] = []
    for metric, pairs in sorted(pairs_by_metric.items()):
        if len(pairs) < min_samples:
            continue
        ref_rmse = float(baseline_rmse.get(metric, 0.0))
        if ref_rmse <= 0.0:
            continue
        y_t = np.array([p[0] for p in pairs], dtype=np.float64)
        y_p = np.array([p[1] for p in pairs], dtype=np.float64)
        live_rmse = float(np.sqrt(np.mean((y_p - y_t) ** 2)))
        ratio = live_rmse / ref_rmse
        status = "DRIFT" if ratio >= ratio_threshold else "OK"
        rows.append(
            {
                "metric": metric,
                "n_samples": len(pairs),
                "live_rmse": round(live_rmse, 4),
                "baseline_rmse": round(ref_rmse, 4),
                "ratio": round(ratio, 4),
                "status": status,
            }
        )

    drifted_metrics = [row["metric"] for row in rows if row["status"] == "DRIFT"]
    return {
        "drifted": bool(drifted_metrics),
        "ratio_threshold": float(ratio_threshold),
        "drifted_metrics": drifted_metrics,
        "rows": rows,
    }
