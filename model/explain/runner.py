from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from common.config import ASSETS_DIR, PROJECT_ROOT, load_yaml_config
from model.core.base import BaseModel
from model.core.data import load_splits, resolve_models_dir
from model.explain.lime_runner import compute_lime_report, compute_shap_lime_agreement
from model.explain.plots import (
    plot_lime_local,
    plot_shap_beeswarm,
    plot_shap_global,
    plot_shap_local,
    plot_shap_vs_lime_agreement,
)
from model.explain.shap_runner import compute_shap_report
from model.registry import ModelRegistry, load_champion


def run_explain(
    cfg: dict[str, Any] | Path | None = None,
    family: str = "baseline",
    model_key: str | None = None,
    root: Path | None = None,
    assets_dir: Path | None = None,
    explain_dir: Path | None = None,
    shap_sample_size: int = 400,
    lime_num_samples: int = 1500,
    top_k: int = 10,
    skip_plots: bool = False,
    random_seed: int = 42,
) -> dict[str, Any]:
    resolved_cfg = cfg if isinstance(cfg, dict) else load_yaml_config(cfg)
    base_root = root or PROJECT_ROOT
    models_dir = resolve_models_dir(resolved_cfg, root=base_root)
    out_assets = assets_dir or (ASSETS_DIR / "model")
    out_explain = explain_dir or (models_dir / "explain")
    out_explain.mkdir(parents=True, exist_ok=True)

    loaded = load_champion(cfg=resolved_cfg, family=family, root=base_root)
    if model_key is not None and model_key != loaded["registry_key"]:
        inst = ModelRegistry.create(model_key)
        bundle = BaseModel.load_bundle(inst.artifact_path(models_dir))
        inst.models = bundle["models"]
        inst.feature_cols = list(bundle["feature_cols"])
        active_key = model_key
        variant = inst.dataset_variant
    else:
        inst = loaded["model"]
        active_key = str(loaded["registry_key"])
        variant = str(loaded["dataset_variant"])

    feature_cols: list[str] = list(inst.feature_cols)
    splits, _, _ = load_splits(variant, resolved_cfg, root=base_root)
    x_train = splits["train"].select(feature_cols).to_numpy().astype(np.float64)
    x_test = splits["test"].select(feature_cols).to_numpy().astype(np.float64)

    rng = np.random.default_rng(random_seed)
    bg_idx = rng.choice(len(x_train), size=min(200, len(x_train)), replace=False)
    eval_idx = rng.choice(
        len(x_test), size=min(shap_sample_size, len(x_test)), replace=False
    )
    x_bg = x_train[bg_idx]
    x_eval = x_test[eval_idx]
    x_latest = x_test[-1:]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        shap_results = compute_shap_report(
            inst, feature_cols, x_bg, x_eval, x_latest, top_k=top_k
        )
        lime_results = compute_lime_report(
            inst,
            feature_cols,
            x_bg,
            x_latest,
            top_k=top_k,
            num_samples=lime_num_samples,
            random_seed=random_seed,
        )
    agreement_rows = compute_shap_lime_agreement(
        shap_results, lime_results, top_k=top_k
    )

    plots: dict[str, str] = {}
    if not skip_plots:
        p_global = plot_shap_global(
            shap_results, active_key, out_assets / "shap_global_importance.png", top_k
        )
        p_local = plot_shap_local(
            shap_results, active_key, out_assets / "shap_local_latest.png"
        )
        p_bee = plot_shap_beeswarm(
            shap_results["y_aqi"]["sv_eval"],
            x_eval,
            feature_cols,
            active_key,
            out_assets / "shap_beeswarm_aqi.png",
        )
        p_lime = plot_lime_local(
            lime_results, active_key, out_assets / "lime_local_latest.png"
        )
        p_agree = plot_shap_vs_lime_agreement(
            agreement_rows,
            active_key,
            out_assets / "shap_vs_lime_agreement.png",
            top_k,
        )
        plots = {
            "shap_global_importance": str(p_global),
            "shap_local_latest": str(p_local),
            "shap_beeswarm_aqi": str(p_bee),
            "lime_local_latest": str(p_lime),
            "shap_vs_lime_agreement": str(p_agree),
        }

    shap_payload = {
        "model_key": active_key,
        "dataset_variant": variant,
        "targets": {
            k: {
                "title": v["title"],
                "estimator_key": v["estimator_key"],
                "explainer": v["explainer"],
                "global_top": v["global_top"],
                "local_top": v["local_top"],
            }
            for k, v in shap_results.items()
        },
    }
    lime_payload = {
        "model_key": active_key,
        "dataset_variant": variant,
        "targets": lime_results,
        "agreement": agreement_rows,
    }
    shap_path = out_explain / f"shap_{active_key}.json"
    lime_path = out_explain / f"lime_{active_key}.json"
    shap_path.write_text(json.dumps(shap_payload, indent=2), encoding="utf-8")
    lime_path.write_text(json.dumps(lime_payload, indent=2), encoding="utf-8")

    return {
        "model_key": active_key,
        "dataset_variant": variant,
        "shap_path": str(shap_path),
        "lime_path": str(lime_path),
        "shap": shap_payload,
        "lime": lime_payload,
        "agreement": agreement_rows,
        "plots": plots,
    }
