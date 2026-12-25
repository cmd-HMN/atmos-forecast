from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from model.core.base import BaseModel
from model.core.data import FLOAT_LEVEL_TARGETS
from model.core.metrics import (
    bounds_from_config,
    clip_predictions,
    rain_classification_metrics,
    tune_rain_threshold,
)
from model.registry import ModelRegistry
from model.statistical.fourier_ridge import (
    DELTA_MAP,
    WIND_TARGETS,
    build_fourier_basis,
)


def _augment_gbdt_features(df: pl.DataFrame, feature_cols: list[str]) -> np.ndarray:
    x_tab = df.select(feature_cols).to_numpy().astype(np.float32)
    if "time" not in df.columns:
        return x_tab
    return np.hstack([x_tab, build_fourier_basis(df).astype(np.float32)])


def _resolve_xgb_device(cfg: dict[str, Any]) -> str:
    gbdt_cfg = cfg.get("models", {}).get("gbdt", {})
    requested = str(gbdt_cfg.get("device", "auto")).lower()
    if requested in ("cpu", "cuda"):
        return requested
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except (ImportError, RuntimeError):
        return "cpu"


def _fit_lgbm_bundle(
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    feature_cols: list[str],
    cfg: dict[str, Any],
) -> tuple[dict[str, Any], list[str], float, dict[str, float]]:
    import lightgbm as lgb

    gbdt_cfg = cfg.get("models", {}).get("gbdt", {})
    n_jobs = int(gbdt_cfg.get("n_jobs", 4))
    seed = int(gbdt_cfg.get("seed", 42))

    x_tr = _augment_gbdt_features(train_df, feature_cols)
    x_va = _augment_gbdt_features(val_df, feature_cols)
    weights = (
        train_df["wind_recency_weight"].to_numpy().astype(np.float64)
        if "wind_recency_weight" in train_df.columns
        else None
    )

    reg_params: dict[str, Any] = {
        "n_estimators": 1500,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "max_depth": 6,
        "min_child_samples": 60,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.7,
        "reg_alpha": 1.0,
        "reg_lambda": 10.0,
        "random_state": seed,
        "n_jobs": n_jobs,
        "verbose": -1,
    }

    models: dict[str, Any] = {}
    delta_targets: list[str] = []
    for y_col in FLOAT_LEVEL_TARGETS:
        yd_col, _ = DELTA_MAP[y_col]
        use_delta = yd_col in train_df.columns and yd_col in val_df.columns
        sw = weights if y_col in WIND_TARGETS else None
        y_tr = train_df[yd_col if use_delta else y_col].to_numpy().astype(np.float64)
        y_va = val_df[yd_col if use_delta else y_col].to_numpy().astype(np.float64)
        reg = lgb.LGBMRegressor(**reg_params)
        reg.fit(
            x_tr,
            y_tr,
            sample_weight=sw,
            eval_set=[(x_va, y_va)],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        if use_delta:
            delta_targets.append(y_col)
        models[y_col] = reg

    y_rain_tr = train_df["y_raining"].to_numpy().astype(np.int64)
    y_rain_va = val_df["y_raining"].to_numpy().astype(np.int64)
    clf = lgb.LGBMClassifier(**reg_params)
    clf.fit(
        x_tr,
        y_rain_tr,
        eval_set=[(x_va, y_rain_va)],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    models["y_raining"] = clf
    va_prob = np.clip(clf.predict_proba(x_va)[:, 1], 0.0, 1.0)
    rain_thr = tune_rain_threshold(y_rain_va, va_prob)
    val_rain_metrics = rain_classification_metrics(y_rain_va, va_prob, rain_thr)

    wet_tr = y_rain_tr == 1
    wet_va = y_rain_va == 1
    wet_reg = lgb.LGBMRegressor(
        n_estimators=1500,
        learning_rate=0.02,
        num_leaves=15,
        max_depth=4,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.6,
        reg_alpha=2.0,
        reg_lambda=20.0,
        random_state=seed,
        n_jobs=n_jobs,
        verbose=-1,
    )
    wet_reg.fit(
        x_tr[wet_tr],
        train_df["y_rain_wet"].to_numpy()[wet_tr].astype(np.float64),
        eval_set=[(x_va[wet_va], val_df["y_rain_wet"].to_numpy()[wet_va].astype(np.float64))],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    models["y_rain_wet"] = wet_reg
    return models, delta_targets, rain_thr, val_rain_metrics


def _fit_xgb_bundle(
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    feature_cols: list[str],
    cfg: dict[str, Any],
) -> tuple[dict[str, Any], list[str], float, dict[str, float]]:
    import xgboost as xgb

    gbdt_cfg = cfg.get("models", {}).get("gbdt", {})
    seed = int(gbdt_cfg.get("seed", 42))
    device = _resolve_xgb_device(cfg)

    x_tr = _augment_gbdt_features(train_df, feature_cols)
    x_va = _augment_gbdt_features(val_df, feature_cols)
    weights = (
        train_df["wind_recency_weight"].to_numpy().astype(np.float64)
        if "wind_recency_weight" in train_df.columns
        else None
    )

    reg_params: dict[str, Any] = {
        "n_estimators": 1500,
        "learning_rate": 0.03,
        "max_depth": 5,
        "min_child_weight": 30,
        "subsample": 0.8,
        "colsample_bytree": 0.7,
        "reg_alpha": 1.0,
        "reg_lambda": 15.0,
        "tree_method": "hist",
        "device": device,
        "early_stopping_rounds": 50,
        "random_state": seed,
    }

    models: dict[str, Any] = {}
    delta_targets: list[str] = []
    for y_col in FLOAT_LEVEL_TARGETS:
        yd_col, _ = DELTA_MAP[y_col]
        use_delta = yd_col in train_df.columns and yd_col in val_df.columns
        sw = weights if y_col in WIND_TARGETS else None
        y_tr = train_df[yd_col if use_delta else y_col].to_numpy().astype(np.float64)
        y_va = val_df[yd_col if use_delta else y_col].to_numpy().astype(np.float64)
        reg = xgb.XGBRegressor(**reg_params)
        reg.fit(x_tr, y_tr, sample_weight=sw, eval_set=[(x_va, y_va)], verbose=False)
        if use_delta:
            delta_targets.append(y_col)
        models[y_col] = reg

    y_rain_tr = train_df["y_raining"].to_numpy().astype(np.int64)
    y_rain_va = val_df["y_raining"].to_numpy().astype(np.int64)
    clf = xgb.XGBClassifier(**reg_params, eval_metric="logloss")
    clf.fit(x_tr, y_rain_tr, eval_set=[(x_va, y_rain_va)], verbose=False)
    models["y_raining"] = clf
    va_prob = np.clip(clf.predict_proba(x_va)[:, 1], 0.0, 1.0)
    rain_thr = tune_rain_threshold(y_rain_va, va_prob)
    val_rain_metrics = rain_classification_metrics(y_rain_va, va_prob, rain_thr)

    wet_tr = y_rain_tr == 1
    wet_va = y_rain_va == 1
    wet_reg = xgb.XGBRegressor(
        n_estimators=1500,
        learning_rate=0.02,
        max_depth=4,
        min_child_weight=30,
        subsample=0.8,
        colsample_bytree=0.6,
        reg_alpha=2.0,
        reg_lambda=25.0,
        tree_method="hist",
        device=device,
        early_stopping_rounds=50,
        random_state=seed,
    )
    wet_reg.fit(
        x_tr[wet_tr],
        train_df["y_rain_wet"].to_numpy()[wet_tr].astype(np.float64),
        eval_set=[(x_va[wet_va], val_df["y_rain_wet"].to_numpy()[wet_va].astype(np.float64))],
        verbose=False,
    )
    models["y_rain_wet"] = wet_reg
    return models, delta_targets, rain_thr, val_rain_metrics


def _predict_gbdt_bundle(
    models: dict[str, Any],
    delta_targets: list[str],
    df: pl.DataFrame,
    feature_cols: list[str],
    cfg: dict[str, Any],
    raw_df: pl.DataFrame | None,
    clip_bounds: bool,
) -> dict[str, np.ndarray]:
    x_arr = _augment_gbdt_features(df, feature_cols)
    base_src = raw_df if raw_df is not None else df
    bounds = bounds_from_config(cfg)
    preds: dict[str, np.ndarray] = {}

    for y_col in FLOAT_LEVEL_TARGETS:
        raw_hat = np.asarray(models[y_col].predict(x_arr), dtype=np.float64)
        _, base_col = DELTA_MAP[y_col]
        if y_col in delta_targets and base_col in base_src.columns:
            hat = base_src[base_col].to_numpy().astype(np.float64) + raw_hat
        else:
            hat = raw_hat
        preds[y_col] = clip_predictions(y_col, hat, bounds) if clip_bounds else hat

    prob = np.asarray(models["y_raining"].predict_proba(x_arr)[:, 1], dtype=np.float64)
    preds["y_raining"] = np.clip(prob, 0.0, 1.0)
    wet_log = np.asarray(models["y_rain_wet"].predict(x_arr), dtype=np.float64)
    wet_mm = np.expm1(np.clip(wet_log, 0.0, None))
    preds["y_rain_wet_mm"] = (
        clip_predictions("y_rain_wet_mm", wet_mm, bounds) if clip_bounds else wet_mm
    )
    return preds


class _BaseGBDTModel(BaseModel):
    family: str = "gbdt"
    dataset_variant: str = "tab_raw"

    def __init__(self) -> None:
        super().__init__()
        self.delta_targets: list[str] = []

    def predict(
        self,
        df: pl.DataFrame,
        feature_cols: list[str],
        cfg: dict[str, Any],
        raw_df: pl.DataFrame | None = None,
    ) -> dict[str, np.ndarray]:
        cols = self.feature_cols or list(feature_cols)
        return _predict_gbdt_bundle(
            self.models,
            self.delta_targets,
            df,
            cols,
            cfg,
            raw_df,
            self.clip_bounds,
        )

    def run_sanity_tests(
        self,
        test_df: pl.DataFrame,
        feature_cols: list[str],
        cfg: dict[str, Any],
        saved_path: Path | None = None,
        raw_test_df: pl.DataFrame | None = None,
    ) -> dict[str, bool]:
        cols = self.feature_cols or list(feature_cols)
        preds = self.predict(test_df, cols, cfg, raw_df=raw_test_df)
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
            inst2.delta_targets = list(reloaded.get("delta_targets", []))
            inst2.clip_bounds = bool(reloaded.get("clip_bounds", True))
            sub_df = test_df.head(32)
            sub_raw = raw_test_df.head(32) if raw_test_df is not None else None
            p1 = self.predict(sub_df, cols, cfg, raw_df=sub_raw)
            p2 = inst2.predict(sub_df, cols, cfg, raw_df=sub_raw)
            reload_ok = all(
                bool(np.allclose(p1[k], p2[k], atol=1e-6)) for k in p1
            )
        return {
            "finite_predictions": finite_ok,
            "physical_bounds": bounds_ok,
            "pickle_reload_parity": reload_ok,
        }

    def save(self, models_dir: Path) -> Path:
        out_path = super().save(models_dir)
        bundle = self.load_bundle(out_path)
        bundle["delta_targets"] = list(self.delta_targets)
        import pickle

        with out_path.open("wb") as handle:
            pickle.dump(bundle, handle, protocol=pickle.HIGHEST_PROTOCOL)
        return out_path


@ModelRegistry.register
class LightGBMDeltaModel(_BaseGBDTModel):
    name: str = "lgbm"
    version: str = "v1"
    description: str = (
        "Regularized LightGBM predicting 24h deltas (yd_*) on unscaled tab_raw "
        "+ 20 Fourier diurnal/annual harmonics with wind recency weights."
    )

    def fit(
        self,
        train_df: pl.DataFrame,
        val_df: pl.DataFrame,
        feature_cols: list[str],
        cfg: dict[str, Any],
    ) -> dict[str, Any]:
        self.feature_cols = list(feature_cols)
        models, delta_targets, thr, val_rain = _fit_lgbm_bundle(
            train_df, val_df, self.feature_cols, cfg
        )
        self.models = models
        self.delta_targets = delta_targets
        self.rain_threshold = thr
        self.rain_clf_metrics["val"] = val_rain
        return {"delta_targets": delta_targets, "rain_threshold": thr}


@ModelRegistry.register
class XGBoostDeltaModel(_BaseGBDTModel):
    name: str = "xgb"
    version: str = "v1"
    description: str = (
        "Regularized XGBoost (hist) predicting 24h deltas (yd_*) on unscaled tab_raw "
        "+ 20 Fourier diurnal/annual harmonics with wind recency weights."
    )

    def fit(
        self,
        train_df: pl.DataFrame,
        val_df: pl.DataFrame,
        feature_cols: list[str],
        cfg: dict[str, Any],
    ) -> dict[str, Any]:
        self.feature_cols = list(feature_cols)
        models, delta_targets, thr, val_rain = _fit_xgb_bundle(
            train_df, val_df, self.feature_cols, cfg
        )
        self.models = models
        self.delta_targets = delta_targets
        self.rain_threshold = thr
        self.rain_clf_metrics["val"] = val_rain
        return {"delta_targets": delta_targets, "rain_threshold": thr}


@ModelRegistry.register
class GBDTBlendModel(_BaseGBDTModel):
    name: str = "gbdt_blend"
    version: str = "v1"
    description: str = (
        "50/50 blend of LightGBM and XGBoost 24h-delta models on unscaled tab_raw "
        "+ 20 Fourier diurnal/annual harmonics."
    )

    def fit(
        self,
        train_df: pl.DataFrame,
        val_df: pl.DataFrame,
        feature_cols: list[str],
        cfg: dict[str, Any],
    ) -> dict[str, Any]:
        self.feature_cols = list(feature_cols)
        lgb_m, lgb_d, _, _ = _fit_lgbm_bundle(
            train_df, val_df, self.feature_cols, cfg
        )
        xgb_m, xgb_d, _, _ = _fit_xgb_bundle(
            train_df, val_df, self.feature_cols, cfg
        )
        self.models = {"lgbm": lgb_m, "xgb": xgb_m}
        self.delta_targets = sorted(set(lgb_d) & set(xgb_d))
        p_va = self.predict(val_df, self.feature_cols, cfg, raw_df=val_df)
        y_rain_va = val_df["y_raining"].to_numpy().astype(np.int64)
        self.rain_threshold = tune_rain_threshold(y_rain_va, p_va["y_raining"])
        self.rain_clf_metrics["val"] = rain_classification_metrics(
            y_rain_va, p_va["y_raining"], self.rain_threshold
        )
        return {"delta_targets": self.delta_targets, "rain_threshold": self.rain_threshold}

    def predict(
        self,
        df: pl.DataFrame,
        feature_cols: list[str],
        cfg: dict[str, Any],
        raw_df: pl.DataFrame | None = None,
    ) -> dict[str, np.ndarray]:
        cols = self.feature_cols or list(feature_cols)
        p_lgb = _predict_gbdt_bundle(
            self.models["lgbm"], self.delta_targets, df, cols, cfg, raw_df, self.clip_bounds
        )
        p_xgb = _predict_gbdt_bundle(
            self.models["xgb"], self.delta_targets, df, cols, cfg, raw_df, self.clip_bounds
        )
        bounds = bounds_from_config(cfg)
        out: dict[str, np.ndarray] = {}
        for k in p_lgb:
            arr = 0.5 * p_lgb[k] + 0.5 * p_xgb[k]
            out[k] = clip_predictions(k, arr, bounds) if self.clip_bounds else arr
        return out
