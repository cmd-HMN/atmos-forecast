from __future__ import annotations

import pickle
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from model.core.data import KPI_TARGETS
from model.core.metrics import bounds_from_config, regression_metrics


class BaseModel(ABC):
    family: str = "baseline"
    name: str = "base"
    version: str = "v1"
    dataset_variant: str = "tab_scaled"
    description: str = ""

    def __init__(self) -> None:
        self.models: dict[str, Any] = {}
        self.feature_cols: list[str] = []
        self.rain_threshold: float | None = None
        self.clip_bounds: bool = True
        self.cv_summary: list[dict[str, Any]] = []
        self.metrics: dict[str, dict[str, dict[str, float]]] = {}
        self.rain_clf_metrics: dict[str, dict[str, float]] = {}

    @classmethod
    def registry_key(cls) -> str:
        return f"{cls.name}_{cls.version}_{cls.dataset_variant}"

    @property
    def artifact_filename(self) -> str:
        return f"{self.registry_key()}.pkl"

    def artifact_path(self, models_dir: Path) -> Path:
        return models_dir / self.family / self.artifact_filename

    @abstractmethod
    def fit(
        self,
        train_df: pl.DataFrame,
        val_df: pl.DataFrame,
        feature_cols: list[str],
        cfg: dict[str, Any],
    ) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def predict(
        self,
        df: pl.DataFrame,
        feature_cols: list[str],
        cfg: dict[str, Any],
        raw_df: pl.DataFrame | None = None,
    ) -> dict[str, np.ndarray]:
        raise NotImplementedError

    def evaluate(
        self,
        splits: dict[str, pl.DataFrame],
        feature_cols: list[str],
        cfg: dict[str, Any],
        raw_splits: dict[str, pl.DataFrame] | None = None,
    ) -> dict[str, dict[str, dict[str, float]]]:
        out: dict[str, dict[str, dict[str, float]]] = {}
        for split_name, df in splits.items():
            raw_df = raw_splits[split_name] if raw_splits is not None else None
            preds = self.predict(df, feature_cols, cfg, raw_df=raw_df)
            split_scores: dict[str, dict[str, float]] = {}
            for tgt in KPI_TARGETS:
                if tgt not in preds:
                    continue
                if tgt == "y_rain_wet_mm":
                    mask = df["y_raining"] == 1
                    y_true = np.expm1(df.filter(mask)["y_rain_wet"].to_numpy())
                    y_hat = preds[tgt][mask.to_numpy()]
                else:
                    y_true = df[tgt].cast(pl.Float64).to_numpy()
                    y_hat = preds[tgt]
                split_scores[tgt] = regression_metrics(y_true, y_hat)
            out[split_name] = split_scores
        self.metrics = out
        return out

    def run_sanity_tests(
        self,
        test_df: pl.DataFrame,
        feature_cols: list[str],
        cfg: dict[str, Any],
        saved_path: Path | None = None,
        raw_test_df: pl.DataFrame | None = None,
    ) -> dict[str, bool]:
        preds = self.predict(test_df, feature_cols, cfg, raw_df=raw_test_df)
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
            if "y_aqi" in reloaded["models"] and "y_aqi" in self.models:
                x_sample = test_df.head(32)[feature_cols].to_numpy()
                p1 = self.models["y_aqi"].predict(x_sample)
                p2 = reloaded["models"]["y_aqi"].predict(x_sample)
                reload_ok = bool(np.allclose(p1, p2, atol=1e-12))
        return {
            "finite_predictions": finite_ok,
            "physical_bounds": bounds_ok,
            "pickle_reload_parity": reload_ok,
        }

    def save(self, models_dir: Path) -> Path:
        out_path = self.artifact_path(models_dir)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        bundle: dict[str, Any] = {
            "registry_key": self.registry_key(),
            "family": self.family,
            "name": self.name,
            "version": self.version,
            "dataset_variant": self.dataset_variant,
            "description": self.description,
            "saved_at_utc": datetime.now(UTC).isoformat(),
            "feature_cols": list(self.feature_cols),
            "target_names": list(self.models.keys()),
            "rain_threshold": self.rain_threshold,
            "clip_bounds": self.clip_bounds,
            "cv_summary": self.cv_summary,
            "metrics": self.metrics,
            "rain_clf_metrics": self.rain_clf_metrics,
            "models": self.models,
        }
        with out_path.open("wb") as handle:
            pickle.dump(bundle, handle, protocol=pickle.HIGHEST_PROTOCOL)
        return out_path

    @classmethod
    def load_bundle(cls, path: Path) -> dict[str, Any]:
        if not path.is_file():
            raise FileNotFoundError(f"Model artifact not found: {path}")
        with path.open("rb") as handle:
            return pickle.load(handle)
