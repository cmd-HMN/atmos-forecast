from __future__ import annotations

from typing import Any, cast

import numpy as np
import polars as pl
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)

from model.core.data import KPI_TARGETS

DEFAULT_BOUNDS: dict[str, tuple[float, float]] = {
    "y_aqi": (0.0, 500.0),
    "y_temp": (-90.0, 60.0),
    "y_humidity": (0.0, 100.0),
    "y_uv_index": (0.0, 15.0),
    "y_wind_speed": (0.0, 120.0),
    "y_rain_wet_mm": (0.0, 500.0),
}


def bounds_from_config(cfg: dict[str, Any]) -> dict[str, tuple[float, float]]:
    raw_bounds = cfg.get("bounds", {})
    mapping = {
        "y_aqi": "aqi",
        "y_temp": "temp",
        "y_humidity": "humidity",
        "y_uv_index": "uv_index",
        "y_wind_speed": "wind_speed",
        "y_rain_wet_mm": "rain_mm",
    }
    resolved: dict[str, tuple[float, float]] = {}
    for tgt, key in mapping.items():
        pair = raw_bounds.get(key)
        resolved[tgt] = (
            (float(pair[0]), float(pair[1]))
            if pair is not None
            else DEFAULT_BOUNDS[tgt]
        )
    return resolved


def clip_predictions(
    target: str,
    y_pred: np.ndarray,
    bounds: dict[str, tuple[float, float]],
) -> np.ndarray:
    if target in bounds:
        lo, hi = bounds[target]
        return np.clip(y_pred, lo, hi)
    return y_pred


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def tune_rain_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    best_thr, best_f1 = 0.5, -1.0
    for thr in np.linspace(0.10, 0.90, 81):
        preds = (probs >= thr).astype(int)
        score = float(f1_score(y_true, preds, zero_division=cast(Any, 0)))
        if score > best_f1:
            best_f1, best_thr = score, float(thr)
    return round(best_thr, 3)


def rain_classification_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    preds = (probs >= threshold).astype(int)
    return {
        "threshold": threshold,
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=cast(Any, 0))), 4),
        "brier": round(float(brier_score_loss(y_true, probs)), 4),
        "pred_wet_pct": round(100.0 * float(np.mean(preds)), 2),
        "true_wet_pct": round(100.0 * float(np.mean(y_true)), 2),
    }


def compare_against_baseline(
    model_metrics: dict[str, dict[str, dict[str, float]]],
    baseline_metrics: dict[str, dict[str, dict[str, float]]],
) -> pl.DataFrame:
    rows: list[dict[str, Any]] = []
    for split_name in ("train", "val", "test"):
        base_sp = baseline_metrics.get(split_name, {})
        mod_sp = model_metrics.get(split_name, {})
        for tgt in KPI_TARGETS:
            if tgt not in base_sp or tgt not in mod_sp:
                continue
            for metric in ("rmse", "mae", "r2"):
                b_val = float(base_sp[tgt][metric])
                m_val = float(mod_sp[tgt][metric])
                delta = m_val - b_val
                pct = (100.0 * delta / abs(b_val)) if abs(b_val) > 1e-12 else 0.0
                improved = (m_val > b_val) if metric == "r2" else (m_val < b_val)
                rows.append(
                    {
                        "split": split_name,
                        "target": tgt,
                        "metric": metric,
                        "baseline": round(b_val, 4),
                        "model": round(m_val, 4),
                        "delta": round(delta, 4),
                        "pct_change": round(pct, 2),
                        "improved": improved,
                    }
                )
    return pl.DataFrame(rows)
