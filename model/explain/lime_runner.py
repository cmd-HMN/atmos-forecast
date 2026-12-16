from __future__ import annotations

from typing import Any

import numpy as np

from model.explain.shap_runner import EXPLAIN_SPECS, resolve_estimator


def compute_lime_report(
    model_inst: Any,
    feature_cols: list[str],
    x_bg: np.ndarray,
    x_latest: np.ndarray,
    top_k: int = 10,
    num_samples: int = 1500,
    random_seed: int = 42,
) -> dict[str, dict[str, Any]]:
    from lime.lime_tabular import LimeTabularExplainer

    explainer = LimeTabularExplainer(
        training_data=x_bg,
        feature_names=feature_cols,
        mode="regression",
        discretize_continuous=False,
        random_state=random_seed,
    )
    results: dict[str, dict[str, Any]] = {}
    for level_key, delta_key, title in EXPLAIN_SPECS:
        est_key, est = resolve_estimator(model_inst, level_key, delta_key)
        exp = explainer.explain_instance(
            x_latest[0],
            est.predict,
            num_features=top_k,
            num_samples=num_samples,
        )
        results[level_key] = {
            "title": title,
            "estimator_key": est_key,
            "local_top": [
                {"feature": str(feat), "weight": round(float(w), 5)}
                for feat, w in exp.as_list()
            ],
        }
    return results


def compute_shap_lime_agreement(
    shap_results: dict[str, dict[str, Any]],
    lime_results: dict[str, dict[str, Any]],
    top_k: int = 10,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for level_key, _, title in EXPLAIN_SPECS:
        if level_key not in shap_results or level_key not in lime_results:
            continue
        shap_set = {r["feature"] for r in shap_results[level_key]["local_top"]}
        lime_set = {r["feature"] for r in lime_results[level_key]["local_top"]}
        shared = sorted(shap_set & lime_set)
        overlap_pct = round(100.0 * len(shared) / max(len(shap_set), 1), 1)
        rows.append(
            {
                "target": level_key,
                "title": title,
                "overlap_count": len(shared),
                "top_k": top_k,
                "overlap_pct": overlap_pct,
                "shared_features": shared,
            }
        )
    return rows
