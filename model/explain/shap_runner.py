from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge, RidgeCV

EXPLAIN_SPECS: tuple[tuple[str, str, str], ...] = (
    ("y_aqi", "yd_aqi", "Air Quality Index (US AQI)"),
    ("y_temp", "yd_temp", "Temperature (°C)"),
    ("y_humidity", "yd_humidity", "Relative Humidity (%)"),
    ("y_uv_index", "yd_uv_index", "UV Index"),
    ("y_wind_speed", "yd_wind_speed", "Wind Speed (m/s)"),
    ("y_rain_wet", "y_rain_wet", "Wet-Hour Rain (log1p mm)"),
)

_LINEAR_TYPES = (LinearRegression, Ridge, RidgeCV, LogisticRegression)
_TREE_TAGS = ("Forest", "Tree", "Boost", "LGBM", "XGB", "CatBoost")


def resolve_estimator(
    model_inst: Any, level_key: str, delta_key: str
) -> tuple[str, Any]:
    use_delta = bool(getattr(model_inst, "use_delta_reconstruction", False))
    if use_delta and delta_key in model_inst.models:
        return delta_key, model_inst.models[delta_key]
    if level_key in model_inst.models:
        return level_key, model_inst.models[level_key]
    raise KeyError(f"Neither '{delta_key}' nor '{level_key}' found in model.models")


def _compute_estimator_shap(
    estimator: Any,
    x_bg: np.ndarray,
    x_eval: np.ndarray,
    x_latest: np.ndarray,
) -> tuple[str, np.ndarray, np.ndarray]:
    import shap

    cls_name = type(estimator).__name__
    if isinstance(estimator, _LINEAR_TYPES):
        explainer: Any = shap.LinearExplainer(estimator, x_bg)
        sv_eval = np.asarray(explainer.shap_values(x_eval), dtype=np.float64)
        sv_latest = np.asarray(explainer.shap_values(x_latest), dtype=np.float64)[0]
        return "LinearExplainer", sv_eval, sv_latest

    if any(tag in cls_name for tag in _TREE_TAGS):
        explainer = shap.TreeExplainer(estimator)
        sv_eval = np.asarray(explainer.shap_values(x_eval), dtype=np.float64)
        sv_latest = np.asarray(explainer.shap_values(x_latest), dtype=np.float64)[0]
        return "TreeExplainer", sv_eval, sv_latest

    bg_summary = shap.kmeans(x_bg, min(25, len(x_bg)))
    explainer = shap.KernelExplainer(estimator.predict, bg_summary)
    sv_eval = np.asarray(
        explainer.shap_values(x_eval[:60], nsamples=100), dtype=np.float64
    )
    sv_latest = np.asarray(
        explainer.shap_values(x_latest, nsamples=100), dtype=np.float64
    )[0]
    return "KernelExplainer", sv_eval, sv_latest


def compute_shap_report(
    model_inst: Any,
    feature_cols: list[str],
    x_bg: np.ndarray,
    x_eval: np.ndarray,
    x_latest: np.ndarray,
    top_k: int = 10,
) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    for level_key, delta_key, title in EXPLAIN_SPECS:
        est_key, est = resolve_estimator(model_inst, level_key, delta_key)
        exp_name, sv_eval, sv_latest = _compute_estimator_shap(
            est, x_bg, x_eval, x_latest
        )
        mean_abs = np.mean(np.abs(sv_eval), axis=0)
        top_idx = np.argsort(mean_abs)[::-1][:top_k]
        local_idx = np.argsort(np.abs(sv_latest))[::-1][:top_k]
        results[level_key] = {
            "title": title,
            "estimator_key": est_key,
            "explainer": exp_name,
            "sv_eval": sv_eval,
            "sv_latest": sv_latest,
            "global_top": [
                {
                    "feature": feature_cols[int(i)],
                    "mean_abs_shap": round(float(mean_abs[int(i)]), 5),
                }
                for i in top_idx
            ],
            "local_top": [
                {
                    "feature": feature_cols[int(i)],
                    "shap_value": round(float(sv_latest[int(i)]), 5),
                }
                for i in local_idx
            ],
        }
    return results
