from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import statsmodels.api as sm

from model.core.base import BaseModel
from model.core.data import FLOAT_LEVEL_TARGETS
from model.core.metrics import (
    bounds_from_config,
    clip_predictions,
    tune_rain_threshold,
)
from model.registry import ModelRegistry

EXOG_OBS_COLS: tuple[str, ...] = (
    "aqi",
    "pm25",
    "temp",
    "humidity",
    "pressure",
    "wind_speed",
    "wind_u",
    "wind_v",
    "rain_mm",
    "raining",
    "cloud_cover",
    "uv_index",
)


def resolve_series_features(df: pl.DataFrame) -> list[str]:
    obs = [c for c in EXOG_OBS_COLS if c in df.columns]
    fourier = sorted(c for c in df.columns if c.startswith("fourier_"))
    return [*obs, *fourier]


def _design_matrix(df: pl.DataFrame, cols: list[str]) -> np.ndarray:
    x_arr = df.select(cols).to_numpy().astype(np.float64)
    return np.asarray(sm.add_constant(x_arr, has_constant="add"), dtype=np.float64)


class _BaseStatisticalModel(BaseModel):
    family: str = "statistical"
    dataset_variant: str = "series"

    def run_sanity_tests(
        self,
        test_df: pl.DataFrame,
        feature_cols: list[str],
        cfg: dict[str, Any],
        saved_path: Path | None = None,
        raw_test_df: pl.DataFrame | None = None,
    ) -> dict[str, bool]:
        cols = self.feature_cols or resolve_series_features(test_df)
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
            clone_inst = type(self)()
            clone_inst.models = reloaded["models"]
            clone_inst.feature_cols = list(reloaded["feature_cols"])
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


@ModelRegistry.register
class FourierOLSModel(_BaseStatisticalModel):
    name: str = "fourier_ols"
    version: str = "v1"
    description: str = "Statsmodels OLS + Logit with exogenous weather/AQI and diurnal/annual Fourier harmonics on series."

    def fit(
        self,
        train_df: pl.DataFrame,
        val_df: pl.DataFrame,
        feature_cols: list[str],
        cfg: dict[str, Any],
    ) -> dict[str, Any]:
        del feature_cols, cfg
        self.feature_cols = resolve_series_features(train_df)
        x_tr = _design_matrix(train_df, self.feature_cols)
        x_va = _design_matrix(val_df, self.feature_cols)

        fitted: dict[str, Any] = {}
        for col in FLOAT_LEVEL_TARGETS:
            y_tr = train_df[col].cast(pl.Float64).to_numpy()
            fitted[col] = sm.OLS(y_tr, x_tr).fit()

        wet_tr = train_df.filter(pl.col("y_raining") == 1)
        fitted["y_rain_wet"] = sm.OLS(
            wet_tr["y_rain_wet"].cast(pl.Float64).to_numpy(),
            _design_matrix(wet_tr, self.feature_cols),
        ).fit()

        y_bin = train_df["y_raining"].cast(pl.Float64).to_numpy()
        logit = sm.Logit(y_bin, x_tr).fit(disp=False)
        fitted["y_raining"] = logit

        val_probs = np.asarray(logit.predict(x_va), dtype=np.float64)
        self.rain_threshold = tune_rain_threshold(
            val_df["y_raining"].to_numpy(), val_probs
        )
        self.models = fitted
        return self.models

    def predict(
        self,
        df: pl.DataFrame,
        feature_cols: list[str],
        cfg: dict[str, Any],
        raw_df: pl.DataFrame | None = None,
    ) -> dict[str, np.ndarray]:
        del feature_cols, raw_df
        cols = self.feature_cols or resolve_series_features(df)
        x_mat = _design_matrix(df, cols)
        bounds = bounds_from_config(cfg)
        preds: dict[str, np.ndarray] = {}

        for col in FLOAT_LEVEL_TARGETS:
            y_hat = np.asarray(self.models[col].predict(x_mat), dtype=np.float64)
            preds[col] = (
                clip_predictions(col, y_hat, bounds) if self.clip_bounds else y_hat
            )

        probs = np.asarray(self.models["y_raining"].predict(x_mat), dtype=np.float64)
        thr = self.rain_threshold if self.rain_threshold is not None else 0.5
        preds["y_raining"] = (probs >= thr).astype(np.float64)

        wet_raw = np.expm1(
            np.asarray(self.models["y_rain_wet"].predict(x_mat), dtype=np.float64)
        )
        preds["y_rain_wet_mm"] = clip_predictions("y_rain_wet_mm", wet_raw, bounds)
        return preds
