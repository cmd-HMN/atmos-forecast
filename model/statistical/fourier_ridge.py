from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import TimeSeriesSplit

from model.core.base import BaseModel
from model.core.data import FLOAT_LEVEL_TARGETS
from model.core.metrics import (
    bounds_from_config,
    clip_predictions,
    tune_rain_threshold,
)
from model.registry import ModelRegistry

DELTA_MAP: dict[str, tuple[str, str]] = {
    "y_aqi": ("yd_aqi", "aqi"),
    "y_temp": ("yd_temp", "temp"),
    "y_humidity": ("yd_humidity", "humidity"),
    "y_uv_index": ("yd_uv_index", "uv_index"),
    "y_wind_speed": ("yd_wind_speed", "wind_speed"),
    "y_wind_u": ("yd_wind_u", "wind_u"),
    "y_wind_v": ("yd_wind_v", "wind_v"),
}
WIND_TARGETS: tuple[str, ...] = ("y_wind_speed", "y_wind_u", "y_wind_v")


def build_fourier_basis(df: pl.DataFrame) -> np.ndarray:
    hours = df["time"].dt.epoch("s").to_numpy().astype(np.float64) / 3600.0
    cols: list[np.ndarray] = []
    for k in range(1, 7):
        ang = 2.0 * np.pi * k * hours / 24.0
        cols.extend([np.sin(ang), np.cos(ang)])
    for k in range(1, 5):
        ang = 2.0 * np.pi * k * hours / (365.25 * 24.0)
        cols.extend([np.sin(ang), np.cos(ang)])
    return np.column_stack(cols)


def _make_tscv(n_samples: int) -> TimeSeriesSplit:
    if n_samples >= 400:
        return TimeSeriesSplit(n_splits=5, gap=48)
    n_splits = max(2, min(5, n_samples // 30))
    gap = min(48, max(0, (n_samples // (n_splits + 2)) - 1))
    return TimeSeriesSplit(n_splits=n_splits, gap=gap)


def _augment_features(df: pl.DataFrame, feature_cols: list[str]) -> np.ndarray:
    x_tab = df.select(feature_cols).to_numpy().astype(np.float64)
    if "time" not in df.columns:
        return x_tab
    return np.hstack([x_tab, build_fourier_basis(df)])


@ModelRegistry.register
class FourierRidgeDeltaModel(BaseModel):
    name: str = "fourier_ridge"
    version: str = "v2"
    family: str = "statistical"
    dataset_variant: str = "tab_scaled"

    def __init__(self) -> None:
        super().__init__()
        self.delta_targets: list[str] = []

    def fit(
        self,
        train_df: pl.DataFrame,
        val_df: pl.DataFrame,
        feature_cols: list[str],
        cfg: dict[str, Any],
        raw_train_df: pl.DataFrame | None = None,
        raw_val_df: pl.DataFrame | None = None,
    ) -> FourierRidgeDeltaModel:
        self.feature_cols = list(feature_cols)
        self.delta_targets = []
        x_tr = _augment_features(train_df, self.feature_cols)
        x_va = _augment_features(val_df, self.feature_cols)
        weights = (
            train_df["wind_recency_weight"].to_numpy().astype(np.float64)
            if "wind_recency_weight" in train_df.columns
            else None
        )
        alphas = np.logspace(-1, 5, 25)
        tscv = _make_tscv(len(x_tr))

        self.models = {}
        for y_col in FLOAT_LEVEL_TARGETS:
            yd_col, _ = DELTA_MAP[y_col]
            sw = weights if y_col in WIND_TARGETS else None
            reg = RidgeCV(alphas=alphas, cv=tscv)
            if yd_col in train_df.columns:
                reg.fit(x_tr, train_df[yd_col].to_numpy().astype(np.float64), sample_weight=sw)
                self.delta_targets.append(y_col)
            else:
                reg.fit(x_tr, train_df[y_col].to_numpy().astype(np.float64), sample_weight=sw)
            self.models[y_col] = reg

        clf = LogisticRegression(C=0.5, max_iter=1000)
        clf.fit(x_tr, train_df["y_raining"].to_numpy().astype(np.int64))
        self.models["y_raining"] = clf
        va_prob = clf.predict_proba(x_va)[:, 1]
        self.rain_threshold = tune_rain_threshold(
            val_df["y_raining"].to_numpy().astype(np.int64), va_prob
        )

        wet_mask = train_df["y_raining"].to_numpy() == 1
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
        x_arr = _augment_features(df, cols)
        base_src = raw_df if raw_df is not None else df
        bounds = bounds_from_config(cfg)
        preds: dict[str, np.ndarray] = {}

        for y_col in FLOAT_LEVEL_TARGETS:
            raw_hat = np.asarray(self.models[y_col].predict(x_arr), dtype=np.float64)
            _, base_col = DELTA_MAP[y_col]
            if y_col in self.delta_targets and base_col in base_src.columns:
                hat = base_src[base_col].to_numpy().astype(np.float64) + raw_hat
            else:
                hat = raw_hat
            preds[y_col] = clip_predictions(y_col, hat, bounds) if self.clip_bounds else hat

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
            "delta_targets": self.delta_targets,
            "rain_threshold": self.rain_threshold,
            "clip_bounds": self.clip_bounds,
            "cv_summary": self.cv_summary,
            "metrics": self.metrics,
        }
        import pickle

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
            clone_inst = FourierRidgeDeltaModel()
            clone_inst.models = reloaded["models"]
            clone_inst.feature_cols = list(reloaded["feature_cols"])
            clone_inst.delta_targets = list(reloaded.get("delta_targets", []))
            clone_inst.rain_threshold = reloaded.get("rain_threshold")
            clone_inst.clip_bounds = bool(reloaded.get("clip_bounds", True))
            n_sample = min(32, test_df.height)
            sample = test_df.head(n_sample)
            raw_sample = raw_test_df.head(n_sample) if raw_test_df is not None else None
            p1 = self.predict(sample, cols, cfg, raw_df=raw_sample)["y_aqi"]
            p2 = clone_inst.predict(sample, clone_inst.feature_cols, cfg, raw_df=raw_sample)["y_aqi"]
            reload_ok = bool(np.allclose(p1, p2, atol=1e-9))
        return {
            "finite_predictions": finite_ok,
            "physical_bounds": bounds_ok,
            "pickle_reload_parity": reload_ok,
        }
