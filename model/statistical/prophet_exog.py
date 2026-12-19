from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from prophet import Prophet
from sklearn.linear_model import LogisticRegression, RidgeCV

from model.core.base import BaseModel
from model.core.data import FLOAT_LEVEL_TARGETS
from model.core.metrics import (
    bounds_from_config,
    clip_predictions,
    tune_rain_threshold,
)
from model.registry import ModelRegistry
from model.statistical.fourier_ridge import _augment_features, _make_tscv

logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
logging.getLogger("prophet").setLevel(logging.ERROR)


def select_top_regressors(
    train_df: pl.DataFrame,
    feature_cols: list[str],
    target_col: str,
    top_k: int = 20,
) -> list[str]:
    y = train_df[target_col].to_numpy().astype(np.float64)
    x_mat = train_df.select(feature_cols).to_numpy().astype(np.float64)
    ranked: list[tuple[float, str]] = []
    for idx, col in enumerate(feature_cols):
        xi = x_mat[:, idx]
        if float(np.std(xi)) < 1e-9:
            continue
        corr = abs(float(np.corrcoef(xi, y)[0, 1]))
        if np.isfinite(corr):
            ranked.append((corr, col))
    ranked.sort(reverse=True)
    return [col for _, col in ranked[:top_k]]


def _to_prophet_frame(
    df: pl.DataFrame,
    reg_cols: list[str],
    target_col: str | None = None,
) -> pd.DataFrame:
    ds = df["time"].dt.replace_time_zone(None).to_list()
    out: dict[str, Any] = {"ds": ds}
    for col in reg_cols:
        out[col] = df[col].to_numpy().astype(np.float64)
    if target_col is not None:
        out["y"] = df[target_col].to_numpy().astype(np.float64)
    return pd.DataFrame(out)


@ModelRegistry.register
class ProphetExogModel(BaseModel):
    name: str = "prophet_exog"
    version: str = "v2"
    family: str = "statistical"
    dataset_variant: str = "tab_scaled"

    def __init__(self, top_k: int = 20) -> None:
        super().__init__()
        self.top_k = top_k
        self.target_regressors: dict[str, list[str]] = {}

    def fit(
        self,
        train_df: pl.DataFrame,
        val_df: pl.DataFrame,
        feature_cols: list[str],
        cfg: dict[str, Any],
        raw_train_df: pl.DataFrame | None = None,
        raw_val_df: pl.DataFrame | None = None,
    ) -> ProphetExogModel:
        self.feature_cols = list(feature_cols)
        self.target_regressors = {}
        self.models = {}

        for y_col in FLOAT_LEVEL_TARGETS:
            regs = select_top_regressors(
                train_df, self.feature_cols, y_col, top_k=self.top_k
            )
            self.target_regressors[y_col] = regs
            pr = Prophet(
                growth="flat",
                seasonality_mode="additive",
                daily_seasonality=True,
                weekly_seasonality=True,
                yearly_seasonality=True,
                seasonality_prior_scale=5.0,
            )
            for reg in regs:
                pr.add_regressor(reg, prior_scale=2.0, standardize=False)
            pr.fit(_to_prophet_frame(train_df, regs, target_col=y_col))
            self.models[y_col] = pr

        x_tr = _augment_features(train_df, self.feature_cols)
        x_va = _augment_features(val_df, self.feature_cols)
        clf = LogisticRegression(C=0.5, max_iter=1000)
        clf.fit(x_tr, train_df["y_raining"].to_numpy().astype(np.int64))
        self.models["y_raining"] = clf
        va_prob = clf.predict_proba(x_va)[:, 1]
        self.rain_threshold = tune_rain_threshold(
            val_df["y_raining"].to_numpy().astype(np.int64), va_prob
        )

        wet_mask = train_df["y_raining"].to_numpy() == 1
        alphas = np.logspace(-1, 5, 25)
        wet_reg = RidgeCV(alphas=alphas, cv=_make_tscv(int(np.sum(wet_mask))))
        wet_reg.fit(
            x_tr[wet_mask],
            train_df.filter(pl.col("y_raining") == 1)["y_rain_wet"]
            .to_numpy()
            .astype(np.float64),
        )
        self.models["y_rain_wet"] = wet_reg
        return self

    def predict(
        self,
        df: pl.DataFrame,
        feature_cols: list[str],
        cfg: dict[str, Any],
        raw_df: pl.DataFrame | None = None,
    ) -> dict[str, np.ndarray]:
        cols = self.feature_cols or list(feature_cols)
        bounds = bounds_from_config(cfg)
        preds: dict[str, np.ndarray] = {}

        for y_col in FLOAT_LEVEL_TARGETS:
            regs = self.target_regressors.get(y_col, cols[: self.top_k])
            fc = self.models[y_col].predict(_to_prophet_frame(df, regs))
            hat = np.asarray(fc["yhat"].to_numpy(), dtype=np.float64)
            preds[y_col] = clip_predictions(y_col, hat, bounds) if self.clip_bounds else hat

        x_arr = _augment_features(df, cols)
        prob = np.asarray(
            self.models["y_raining"].predict_proba(x_arr)[:, 1], dtype=np.float64
        )
        preds["y_raining"] = np.clip(prob, 0.0, 1.0)
        wet_log = np.asarray(self.models["y_rain_wet"].predict(x_arr), dtype=np.float64)
        wet_mm = np.expm1(np.clip(wet_log, 0.0, None))
        preds["y_rain_wet_mm"] = (
            clip_predictions("y_rain_wet_mm", wet_mm, bounds)
            if self.clip_bounds
            else wet_mm
        )
        return preds

    def save(self, models_dir: Path) -> Path:
        path = self.artifact_path(models_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        bundle = {
            "registry_key": self.registry_key(),
            "name": self.name,
            "version": self.version,
            "family": self.family,
            "dataset_variant": self.dataset_variant,
            "models": self.models,
            "feature_cols": self.feature_cols,
            "target_regressors": self.target_regressors,
            "top_k": self.top_k,
            "rain_threshold": self.rain_threshold,
            "clip_bounds": self.clip_bounds,
            "cv_summary": self.cv_summary,
            "metrics": self.metrics,
        }
        with path.open("wb") as fh:
            pickle.dump(bundle, fh, protocol=pickle.HIGHEST_PROTOCOL)
        return path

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
            clone_inst = ProphetExogModel(top_k=int(reloaded.get("top_k", self.top_k)))
            clone_inst.models = reloaded["models"]
            clone_inst.feature_cols = list(reloaded["feature_cols"])
            clone_inst.target_regressors = dict(reloaded.get("target_regressors", {}))
            clone_inst.rain_threshold = reloaded.get("rain_threshold")
            clone_inst.clip_bounds = bool(reloaded.get("clip_bounds", True))
            sample = test_df.head(min(32, test_df.height))
            p1 = self.predict(sample, cols, cfg)["y_aqi"]
            p2 = clone_inst.predict(sample, clone_inst.feature_cols, cfg)["y_aqi"]
            reload_ok = bool(np.allclose(p1, p2, atol=1e-9))
        return {
            "finite_predictions": finite_ok,
            "physical_bounds": bounds_ok,
            "pickle_reload_parity": reload_ok,
        }
