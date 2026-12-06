from typing import Any

import numpy as np
import polars as pl
from scipy import stats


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
