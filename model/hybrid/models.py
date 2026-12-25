from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy.optimize import minimize

from model.core.base import BaseModel
from model.core.data import KPI_TARGETS, resolve_models_dir
from model.core.metrics import (
    bounds_from_config,
    clip_predictions,
    rain_classification_metrics,
    regression_metrics,
    tune_rain_threshold,
)
from model.registry import ModelRegistry

logger = logging.getLogger("model")

HYBRID_SUBVARIANTS: tuple[str, ...] = ("tab_raw", "tab_scaled", "series", "seq")


def _hydrate_member(
    family: str,
    registry_key: str,
    models_dir: Path,
) -> BaseModel | None:
    artifact_path = models_dir / family / f"{registry_key}.pkl"
    if not artifact_path.is_file():
        return None
    inst = ModelRegistry.create(registry_key)
    bundle = BaseModel.load_bundle(artifact_path)
    inst.models = bundle["models"]
    inst.feature_cols = list(bundle["feature_cols"])
    inst.rain_threshold = bundle.get("rain_threshold")
    inst.clip_bounds = bool(bundle.get("clip_bounds", True))
    inst.cv_summary = list(bundle.get("cv_summary", []))
    for extra_attr in ("delta_targets", "target_regressors", "top_k"):
        if extra_attr in bundle and hasattr(inst, extra_attr):
            setattr(inst, extra_attr, bundle[extra_attr])
    return inst


def _predict_member(
    inst: BaseModel,
    bundle_df: dict[str, Any],
    cfg: dict[str, Any],
) -> dict[str, np.ndarray]:
    variant = inst.dataset_variant
    frame = bundle_df[variant]
    if variant == "seq":
        raw_df = bundle_df.get("tab_raw")
        if raw_df is not None and isinstance(frame, dict) and "X" in frame:
            n_seq = len(frame["X"])
            if raw_df.height > n_seq:
                raw_df = raw_df.tail(n_seq)
        preds = inst.predict(frame, inst.feature_cols, cfg, raw_df=raw_df)
    elif variant == "series":
        preds = inst.predict(frame, inst.feature_cols, cfg, raw_df=frame)
    else:
        raw_df = bundle_df.get("tab_raw") if variant != "tab_raw" else frame
        preds = inst.predict(frame, inst.feature_cols, cfg, raw_df=raw_df)
    return {k: np.asarray(preds[k], dtype=np.float64) for k in KPI_TARGETS if k in preds}


class _BaseHybridModel(BaseModel):
    family: str = "hybrid"
    dataset_variant: str = "hybrid"
    MEMBER_SPECS: tuple[tuple[str, str], ...] = ()

    def __init__(self) -> None:
        super().__init__()
        self._member_cache: dict[str, BaseModel] = {}

    def _get_members(
        self,
        specs: list[tuple[str, str]],
        cfg: dict[str, Any],
    ) -> list[tuple[str, str, BaseModel]]:
        models_dir = resolve_models_dir(cfg)
        loaded: list[tuple[str, str, BaseModel]] = []
        for fam, key in specs:
            if key in self._member_cache:
                loaded.append((fam, key, self._member_cache[key]))
                continue
            inst = _hydrate_member(fam, key, models_dir)
            if inst is None:
                logger.warning(
                    f"{self.registry_key()}: missing member {fam}/{key}.pkl — skipping"
                )
                continue
            self._member_cache[key] = inst
            loaded.append((fam, key, inst))
        return loaded

    def fit(
        self,
        train_df: Any,
        val_df: Any,
        feature_cols: list[str],
        cfg: dict[str, Any],
    ) -> dict[str, Any]:
        self.feature_cols = list(feature_cols)
        self._member_cache = {}
        members = self._get_members(list(self.MEMBER_SPECS), cfg)
        if len(members) < 2:
            raise RuntimeError(
                f"{self.registry_key()} requires at least 2 saved member artifacts; "
                f"found {len(members)} from {self.MEMBER_SPECS}."
            )

        member_preds = [_predict_member(inst, val_df, cfg) for _, _, inst in members]
        min_len = min(len(p[KPI_TARGETS[0]]) for p in member_preds)
        aligned_preds = [
            {k: arr[-min_len:] for k, arr in p.items()} for p in member_preds
        ]

        va_raw: pl.DataFrame = val_df["tab_raw"].tail(min_len)
        wet_mask = va_raw["y_raining"].to_numpy() == 1
        n_m = len(members)
        weights: dict[str, list[float]] = {}
        blended_va: dict[str, np.ndarray] = {}

        for tgt in KPI_TARGETS:
            mat = np.column_stack([p[tgt] for p in aligned_preds])
            if tgt == "y_rain_wet_mm":
                y_true = np.expm1(va_raw["y_rain_wet"].to_numpy().astype(np.float64))
                fit_m, fit_y = (mat[wet_mask], y_true[wet_mask]) if np.any(wet_mask) else (mat, y_true)
            else:
                y_true = va_raw[tgt].cast(pl.Float64).to_numpy()
                fit_m, fit_y = mat, y_true

            def _obj(w: np.ndarray, fm: np.ndarray = fit_m, fy: np.ndarray = fit_y) -> float:
                return float(np.mean((fm @ w - fy) ** 2))

            res = minimize(
                _obj,
                np.ones(n_m) / n_m,
                method="SLSQP",
                bounds=[(0.0, 1.0)] * n_m,
                constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
            )
            w_opt = np.clip(np.asarray(res.x, dtype=np.float64), 0.0, 1.0)
            w_opt = w_opt / max(float(np.sum(w_opt)), 1e-12)
            weights[tgt] = [round(float(x), 6) for x in w_opt]
            blended_va[tgt] = mat @ w_opt

        y_rain_va = va_raw["y_raining"].to_numpy().astype(np.int64)
        self.rain_threshold = tune_rain_threshold(y_rain_va, blended_va["y_raining"])
        self.rain_clf_metrics["val"] = rain_classification_metrics(
            y_rain_va, blended_va["y_raining"], self.rain_threshold
        )
        self.models = {
            "member_specs": [(fam, key) for fam, key, _ in members],
            "weights": weights,
        }
        return {
            "n_members": n_m,
            "members": [key for _, key, _ in members],
            "rain_threshold": self.rain_threshold,
        }

    def predict(
        self,
        df: Any,
        feature_cols: list[str],
        cfg: dict[str, Any],
        raw_df: Any = None,
    ) -> dict[str, np.ndarray]:
        specs: list[tuple[str, str]] = [
            (str(f), str(k)) for f, k in self.models["member_specs"]
        ]
        members = self._get_members(specs, cfg)
        if len(members) != len(specs):
            missing = {k for _, k in specs} - {k for _, k, _ in members}
            raise FileNotFoundError(
                f"{self.registry_key()} missing saved member artifacts: {sorted(missing)}"
            )

        member_preds = [_predict_member(inst, df, cfg) for _, _, inst in members]
        min_len = min(len(p[KPI_TARGETS[0]]) for p in member_preds)
        aligned_preds = [
            {k: arr[-min_len:] for k, arr in p.items()} for p in member_preds
        ]

        weights = self.models["weights"]
        bounds = bounds_from_config(cfg)
        out: dict[str, np.ndarray] = {}
        for tgt in KPI_TARGETS:
            w = np.asarray(weights[tgt], dtype=np.float64)
            mat = np.column_stack([p[tgt] for p in aligned_preds])
            hat = mat @ w
            out[tgt] = clip_predictions(tgt, hat, bounds) if self.clip_bounds else hat
        return out

    def evaluate(
        self,
        splits: dict[str, Any],
        feature_cols: list[str],
        cfg: dict[str, Any],
        raw_splits: dict[str, Any] | None = None,
    ) -> dict[str, dict[str, dict[str, float]]]:
        out: dict[str, dict[str, dict[str, float]]] = {}
        for split_name, bundle_df in splits.items():
            preds = self.predict(bundle_df, feature_cols, cfg)
            n_pred = len(preds[KPI_TARGETS[0]])
            truth_df: pl.DataFrame = bundle_df["tab_raw"].tail(n_pred)
            split_scores: dict[str, dict[str, float]] = {}
            for tgt in KPI_TARGETS:
                if tgt == "y_rain_wet_mm":
                    mask = truth_df["y_raining"].to_numpy() == 1
                    y_true = np.expm1(
                        truth_df["y_rain_wet"].to_numpy()[mask].astype(np.float64)
                    )
                    y_hat = preds[tgt][mask]
                else:
                    y_true = truth_df[tgt].cast(pl.Float64).to_numpy()
                    y_hat = preds[tgt]
                split_scores[tgt] = regression_metrics(y_true, y_hat)
            out[split_name] = split_scores
        self.metrics = out
        return out

    def run_sanity_tests(
        self,
        test_df: Any,
        feature_cols: list[str],
        cfg: dict[str, Any],
        saved_path: Path | None = None,
        raw_test_df: Any = None,
    ) -> dict[str, bool]:
        preds = self.predict(test_df, feature_cols, cfg)
        finite_ok = all(bool(np.all(np.isfinite(arr))) for arr in preds.values())
        bounds = bounds_from_config(cfg)
        bounds_ok = True
        if self.clip_bounds:
            for tgt, (lo, hi) in bounds.items():
                if tgt in preds:
                    arr = preds[tgt]
                    if float(np.min(arr)) < lo - 1e-6 or float(np.max(arr)) > hi + 1e-6:
                        bounds_ok = False
        reload_ok = True
        if saved_path is not None and saved_path.is_file():
            reloaded = self.load_bundle(saved_path)
            inst2 = type(self)()
            inst2.models = reloaded["models"]
            inst2.feature_cols = list(reloaded["feature_cols"])
            inst2.clip_bounds = bool(reloaded.get("clip_bounds", True))
            sub_bundle: dict[str, Any] = {}
            for var, frame in test_df.items():
                if isinstance(frame, dict):
                    sub_bundle[var] = {
                        k: (v[-32:] if k in ("X", "times", "y_scaled", "y_raw", "y_raining", "y_rain_wet") else v)
                        for k, v in frame.items()
                    }
                else:
                    sub_bundle[var] = frame.tail(32)
            p1 = self.predict(sub_bundle, feature_cols, cfg)
            p2 = inst2.predict(sub_bundle, feature_cols, cfg)
            reload_ok = all(bool(np.allclose(p1[k], p2[k], atol=1e-6)) for k in p1)
        return {
            "finite_predictions": finite_ok,
            "physical_bounds": bounds_ok,
            "pickle_reload_parity": reload_ok,
        }


@ModelRegistry.register
class HybridK4Model(_BaseHybridModel):
    name: str = "hybrid_k4"
    version: str = "v1"
    description: str = (
        "Greedy K=4 elbow cross-family SLSQP hybrid (deep_ensemble_v6_seq, "
        "xgb_v1_tab_raw, linear_v2_tab_scaled, fourier_ols_v1_series) achieving "
        "+18.58% Test RMSE gain with HF Spaces two-tier drift-retraining support."
    )
    MEMBER_SPECS: tuple[tuple[str, str], ...] = (
        ("deep", "deep_ensemble_v6_seq"),
        ("gbdt", "xgb_v1_tab_raw"),
        ("baseline", "linear_v2_tab_scaled"),
        ("statistical", "fourier_ols_v1_series"),
    )


@ModelRegistry.register
class HybridTop6Model(_BaseHybridModel):
    name: str = "hybrid_top6"
    version: str = "v1"
    description: str = (
        "Top-6 cross-family SLSQP hybrid (fourier_ridge_v2, prophet_exog_v2, "
        "deep_ensemble_v6_seq, res_bigru_v1_seq, lgbm_v1_tab_raw, xgb_v1_tab_raw) "
        "achieving +18.61% Test RMSE gain across all 9 KPIs."
    )
    MEMBER_SPECS: tuple[tuple[str, str], ...] = (
        ("statistical", "fourier_ridge_v2_tab_scaled"),
        ("statistical", "prophet_exog_v2_tab_scaled"),
        ("deep", "deep_ensemble_v6_seq"),
        ("deep", "res_bigru_v1_seq"),
        ("gbdt", "lgbm_v1_tab_raw"),
        ("gbdt", "xgb_v1_tab_raw"),
    )


@ModelRegistry.register
class HybridCPU5Model(_BaseHybridModel):
    name: str = "hybrid_cpu5"
    version: str = "v1"
    description: str = (
        "PyTorch-free CPU-only 5-model SLSQP hybrid (linear_v4, fourier_ridge_v2, "
        "prophet_exog_v2, lgbm_v1_tab_raw, xgb_v1_tab_raw) achieving +18.30% Test "
        "RMSE gain for pure-CPU retraining."
    )
    MEMBER_SPECS: tuple[tuple[str, str], ...] = (
        ("baseline", "linear_v4_tab_scaled"),
        ("statistical", "fourier_ridge_v2_tab_scaled"),
        ("statistical", "prophet_exog_v2_tab_scaled"),
        ("gbdt", "lgbm_v1_tab_raw"),
        ("gbdt", "xgb_v1_tab_raw"),
    )
