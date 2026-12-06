from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import polars as pl
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge, RidgeCV
from sklearn.model_selection import KFold, TimeSeriesSplit, cross_validate

from model.core.base import BaseModel
from model.core.data import (
    ALL_REG_TARGETS,
    BINARY_TARGETS,
    DELTA_TO_BASE,
    FLOAT_LEVEL_TARGETS,
)
from model.core.metrics import (
    bounds_from_config,
    clip_predictions,
    rain_classification_metrics,
    tune_rain_threshold,
)
from model.registry import ModelRegistry

RIDGE_ALPHAS: np.ndarray = np.logspace(0, 5, 20)


def _score_cv(
    estimator: Any,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    cv: TimeSeriesSplit | KFold,
) -> dict[str, float]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        res = cross_validate(
            clone(estimator),
            x_arr,
            y_arr,
            cv=cv,
            scoring={
                "rmse": "neg_root_mean_squared_error",
                "mae": "neg_mean_absolute_error",
                "r2": "r2",
            },
            n_jobs=-1,
        )
    return {
        "cv_rmse_mean": round(float(-np.mean(res["test_rmse"])), 4),
        "cv_rmse_std": round(float(np.std(res["test_rmse"])), 4),
        "cv_mae_mean": round(float(-np.mean(res["test_mae"])), 4),
        "cv_r2_mean": round(float(np.mean(res["test_r2"])), 4),
    }


def _fit_target_group(
    x_arr: np.ndarray,
    df: pl.DataFrame,
    targets: list[str],
    estimator: Any,
    cv: TimeSeriesSplit | KFold,
    sample_weight: np.ndarray | None = None,
    weight_match: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cv_rows: list[dict[str, Any]] = []
    fitted: dict[str, Any] = {}
    for col in targets:
        y_arr = df[col].cast(pl.Float64).to_numpy()
        model: Any = clone(estimator)
        use_w = sample_weight is not None and (
            weight_match is None or weight_match in col
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            if use_w:
                model.fit(x_arr, y_arr, sample_weight=sample_weight)
            else:
                model.fit(x_arr, y_arr)
        cv_est = (
            Ridge(alpha=float(model.alpha_ or 1.0))
            if isinstance(model, RidgeCV)
            else estimator
        )
        cv_rows.append({"target": col, **_score_cv(cv_est, x_arr, y_arr, cv)})
        fitted[col] = model
    return cv_rows, fitted


class _BaseLinearModel(BaseModel):
    family: str = "baseline"
    name: str = "linear"
    use_time_series_cv: bool = False
    use_wind_weights: bool = False
    use_delta_reconstruction: bool = False
    tune_threshold: bool = True

    def _build_estimators(self, cfg: dict[str, Any]) -> tuple[Any, Any, Any]:
        alpha = float(cfg.get("models", {}).get("ridge_alpha", 100.0))
        return (
            Ridge(alpha=alpha),
            LogisticRegression(max_iter=1000),
            Ridge(alpha=alpha),
        )

    def _build_cv(self, cfg: dict[str, Any]) -> TimeSeriesSplit | KFold:
        n_splits = int(cfg.get("models", {}).get("cv_splits", 5))
        if self.use_time_series_cv:
            gap = int(cfg.get("time", {}).get("embargo_hours", 48))
            return TimeSeriesSplit(n_splits=n_splits, gap=gap)
        return KFold(n_splits=n_splits, shuffle=False)

    def fit(
        self,
        train_df: pl.DataFrame,
        val_df: pl.DataFrame,
        feature_cols: list[str],
        cfg: dict[str, Any],
    ) -> dict[str, Any]:
        self.feature_cols = list(feature_cols)
        reg_est, clf_est, wet_est = self._build_estimators(cfg)
        cv = self._build_cv(cfg)
        x_tr = train_df[self.feature_cols].to_numpy()
        w_tr = (
            train_df["wind_recency_weight"].to_numpy()
            if self.use_wind_weights and "wind_recency_weight" in train_df.columns
            else None
        )

        cv_reg, m_reg = _fit_target_group(
            x_tr,
            train_df,
            ALL_REG_TARGETS,
            reg_est,
            cv,
            sample_weight=w_tr,
            weight_match="wind",
        )
        cv_clf, m_clf = _fit_target_group(
            x_tr,
            train_df,
            BINARY_TARGETS,
            clf_est,
            cv,
        )
        wet_df = train_df.filter(pl.col("y_raining") == 1)
        wet_cv = KFold(
            n_splits=min(
                int(cfg.get("models", {}).get("cv_splits", 5)), max(wet_df.height, 2)
            ),
            shuffle=False,
        )
        cv_wet, m_wet = _fit_target_group(
            wet_df[self.feature_cols].to_numpy(),
            wet_df,
            ["y_rain_wet"],
            wet_est,
            wet_cv,
        )

        self.models = {**m_reg, **m_clf, **m_wet}
        self.cv_summary = [*cv_reg, *cv_clf, *cv_wet]
        if self.tune_threshold:
            probs = self.models["y_raining"].predict_proba(
                val_df[self.feature_cols].to_numpy()
            )[:, 1]
            self.rain_threshold = tune_rain_threshold(
                val_df["y_raining"].to_numpy(), probs
            )
        else:
            self.rain_threshold = None
        return self.models

    def predict(
        self,
        df: pl.DataFrame,
        feature_cols: list[str],
        cfg: dict[str, Any],
        raw_df: pl.DataFrame | None = None,
    ) -> dict[str, np.ndarray]:
        x_arr = df[feature_cols].to_numpy()
        bounds = bounds_from_config(cfg)
        preds: dict[str, np.ndarray] = {}

        for col in FLOAT_LEVEL_TARGETS:
            if self.use_delta_reconstruction and col in DELTA_TO_BASE:
                delta_col, base_col = DELTA_TO_BASE[col]
                base_src = raw_df if raw_df is not None else df
                y_hat = base_src[base_col].to_numpy() + self.models[delta_col].predict(
                    x_arr
                )
            else:
                y_hat = self.models[col].predict(x_arr)
            preds[col] = (
                clip_predictions(col, y_hat, bounds) if self.clip_bounds else y_hat
            )

        if self.rain_threshold is not None:
            probs = self.models["y_raining"].predict_proba(x_arr)[:, 1]
            preds["y_raining"] = (probs >= self.rain_threshold).astype(np.float64)
        else:
            preds["y_raining"] = (
                self.models["y_raining"].predict(x_arr).astype(np.float64)
            )

        wet_raw = np.expm1(self.models["y_rain_wet"].predict(x_arr))
        preds["y_rain_wet_mm"] = clip_predictions("y_rain_wet_mm", wet_raw, bounds)
        return preds

    def evaluate(
        self,
        splits: dict[str, pl.DataFrame],
        feature_cols: list[str],
        cfg: dict[str, Any],
        raw_splits: dict[str, pl.DataFrame] | None = None,
    ) -> dict[str, dict[str, dict[str, float]]]:
        metrics = super().evaluate(splits, feature_cols, cfg, raw_splits=raw_splits)
        thr = self.rain_threshold if self.rain_threshold is not None else 0.5
        clf = self.models["y_raining"]
        self.rain_clf_metrics = {
            name: rain_classification_metrics(
                df["y_raining"].to_numpy(),
                clf.predict_proba(df[feature_cols].to_numpy())[:, 1],
                threshold=thr,
            )
            for name, df in splits.items()
        }
        return metrics


@ModelRegistry.register
class LinearV1Raw(_BaseLinearModel):
    version: str = "v1"
    dataset_variant: str = "tab_raw"
    description: str = (
        "OLS + balanced LogReg + wet-only OLS on tab_raw (no bounds clipping)."
    )
    tune_threshold: bool = False

    def __init__(self) -> None:
        super().__init__()
        self.clip_bounds = False

    def _build_estimators(self, cfg: dict[str, Any]) -> tuple[Any, Any, Any]:
        return (
            LinearRegression(),
            LogisticRegression(class_weight="balanced", max_iter=100),
            LinearRegression(),
        )


@ModelRegistry.register
class LinearV2ScaledRidge(_BaseLinearModel):
    version: str = "v2"
    dataset_variant: str = "tab_scaled"
    description: str = "Ridge(alpha=100) + val-tuned LogReg + wet-only Ridge + bounds clipping on tab_scaled."


@ModelRegistry.register
class LinearV3RidgeCV(_BaseLinearModel):
    version: str = "v3"
    dataset_variant: str = "tab_scaled"
    description: str = "Per-target RidgeCV (48h-gap TimeSeriesSplit) + wind recency weights + LogReg(C=0.2) on tab_scaled."
    use_time_series_cv: bool = True
    use_wind_weights: bool = True

    def _build_estimators(self, cfg: dict[str, Any]) -> tuple[Any, Any, Any]:
        gap = int(cfg.get("time", {}).get("embargo_hours", 48))
        n_splits = int(cfg.get("models", {}).get("cv_splits", 5))
        inner_cv = TimeSeriesSplit(n_splits=n_splits, gap=gap)
        return (
            RidgeCV(
                alphas=RIDGE_ALPHAS,
                cv=inner_cv,
                scoring="neg_root_mean_squared_error",
            ),
            LogisticRegression(C=0.2, max_iter=300),
            RidgeCV(
                alphas=RIDGE_ALPHAS,
                cv=n_splits,
                scoring="neg_root_mean_squared_error",
            ),
        )


@ModelRegistry.register
class LinearV4DeltaRidgeCV(LinearV3RidgeCV):
    version: str = "v4"
    dataset_variant: str = "tab_scaled"
    description: str = "Delta-reconstructed RidgeCV (y_hat = x(t) + yd_hat) + wind recency weights + bounds clipping on tab_scaled."
    use_delta_reconstruction: bool = True
