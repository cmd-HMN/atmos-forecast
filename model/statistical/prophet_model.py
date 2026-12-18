from __future__ import annotations

import logging
import warnings
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import statsmodels.api as sm

from model.core.data import FLOAT_LEVEL_TARGETS
from model.core.metrics import (
    bounds_from_config,
    clip_predictions,
    tune_rain_threshold,
)
from model.registry import ModelRegistry
from model.statistical.fourier_ols import (
    EXOG_OBS_COLS,
    _BaseStatisticalModel,
    _design_matrix,
    resolve_series_features,
)


def _to_prophet_frame(
    df: pl.DataFrame,
    reg_cols: list[str],
    target: str | None = None,
    horizon_hours: int = 24,
) -> pd.DataFrame:
    cols = ["time", *reg_cols] + ([target] if target is not None else [])
    pdf = df.select(cols).to_pandas()
    pdf["ds"] = pd.to_datetime(pdf["time"], utc=True).dt.tz_localize(
        None
    ) + pd.Timedelta(hours=horizon_hours)
    pdf = pdf.drop(columns=["time"])
    if target is not None:
        pdf = pdf.rename(columns={target: "y"})
    return pdf


@ModelRegistry.register
class ProphetFlatModel(_BaseStatisticalModel):
    name: str = "prophet"
    version: str = "v1"
    description: str = "Meta Prophet (growth=flat, daily+yearly seasonality) with exogenous weather/AQI regressors + Logit rain model on series."

    def fit(
        self,
        train_df: pl.DataFrame,
        val_df: pl.DataFrame,
        feature_cols: list[str],
        cfg: dict[str, Any],
    ) -> dict[str, Any]:
        del feature_cols
        from prophet import Prophet

        logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
        logging.getLogger("prophet").setLevel(logging.ERROR)

        self.feature_cols = resolve_series_features(train_df)
        reg_cols = [c for c in EXOG_OBS_COLS if c in train_df.columns]
        horizon_hours = int(cfg.get("time", {}).get("horizon_hours", 24))

        fitted: dict[str, Any] = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for col in FLOAT_LEVEL_TARGETS:
                tr_pdf = _to_prophet_frame(
                    train_df, reg_cols, target=col, horizon_hours=horizon_hours
                )
                model = Prophet(
                    growth="flat",
                    daily_seasonality=True,
                    yearly_seasonality=True,
                    weekly_seasonality=False,
                    changepoint_prior_scale=0.05,
                )
                for reg in reg_cols:
                    model.add_regressor(reg)
                model.fit(tr_pdf)
                fitted[col] = model

            x_tr = _design_matrix(train_df, self.feature_cols)
            x_va = _design_matrix(val_df, self.feature_cols)
            wet_tr = train_df.filter(pl.col("y_raining") == 1)
            fitted["y_rain_wet"] = sm.OLS(
                wet_tr["y_rain_wet"].cast(pl.Float64).to_numpy(),
                _design_matrix(wet_tr, self.feature_cols),
            ).fit()
            logit = sm.Logit(
                train_df["y_raining"].cast(pl.Float64).to_numpy(), x_tr
            ).fit(disp=False)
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
        reg_cols = [c for c in EXOG_OBS_COLS if c in df.columns]
        horizon_hours = int(cfg.get("time", {}).get("horizon_hours", 24))
        base_pdf = _to_prophet_frame(df, reg_cols, horizon_hours=horizon_hours)
        x_mat = _design_matrix(df, cols)
        bounds = bounds_from_config(cfg)
        preds: dict[str, np.ndarray] = {}

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for col in FLOAT_LEVEL_TARGETS:
                fc = self.models[col].predict(base_pdf)
                y_hat = np.asarray(fc["yhat"].to_numpy(), dtype=np.float64)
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
