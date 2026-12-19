from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

import model.statistical
from common.config import PROJECT_ROOT, load_yaml_config
from model.core.data import KPI_TARGETS
from model.registry import ModelRegistry
from model.statistical.fourier_ols import FourierOLSModel
from model.statistical.fourier_ridge import FourierRidgeDeltaModel
from model.statistical.prophet_model import _to_prophet_frame


def _synthetic_series(n: int = 120, seed: int = 17) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    base = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    times = [base + timedelta(hours=i) for i in range(n)]
    hours = np.arange(n, dtype=np.float64)
    data: dict[str, Any] = {
        "time": times,
        "aqi": np.clip(140.0 + rng.normal(0, 20, n), 10.0, 400.0),
        "pm25": np.clip(60.0 + rng.normal(0, 10, n), 5.0, 300.0),
        "temp": np.clip(22.0 + rng.normal(0, 3, n), 0.0, 50.0),
        "humidity": np.clip(65.0 + rng.normal(0, 8, n), 10.0, 95.0),
        "pressure": np.clip(1012.0 + rng.normal(0, 2, n), 980.0, 1035.0),
        "wind_speed": np.clip(2.5 + rng.normal(0, 0.5, n), 0.1, 15.0),
        "wind_u": rng.normal(0, 1.0, n),
        "wind_v": rng.normal(0, 1.0, n),
        "rain_mm": np.where(rng.uniform(0, 1, n) < 0.25, rng.uniform(0.2, 3.0, n), 0.0),
        "raining": (rng.uniform(0, 1, n) < 0.25).astype(np.int8),
        "cloud_cover": np.clip(rng.uniform(0, 100, n), 0.0, 100.0),
        "uv_index": np.clip(rng.uniform(0, 8, n), 0.0, 12.0),
        "fourier_day_sin_1": np.sin(2.0 * np.pi * hours / 24.0),
        "fourier_day_cos_1": np.cos(2.0 * np.pi * hours / 24.0),
        "fourier_year_sin_1": np.sin(2.0 * np.pi * hours / 8760.0),
        "fourier_year_cos_1": np.cos(2.0 * np.pi * hours / 8760.0),
    }
    data["y_aqi"] = np.clip(data["aqi"] * 0.8 + 25.0 + rng.normal(0, 4, n), 10.0, 450.0)
    data["y_temp"] = data["temp"] + rng.normal(0, 0.8, n)
    data["y_humidity"] = np.clip(data["humidity"] + rng.normal(0, 2.5, n), 5.0, 99.0)
    data["y_uv_index"] = np.clip(data["uv_index"] + rng.normal(0, 0.3, n), 0.0, 12.0)
    data["y_wind_speed"] = np.clip(
        data["wind_speed"] + rng.normal(0, 0.3, n), 0.1, 15.0
    )
    data["y_wind_u"] = rng.normal(0, 1.0, n)
    data["y_wind_v"] = rng.normal(0, 1.0, n)
    wet = (rng.uniform(0, 1, n) < 0.3).astype(np.int8)
    data["y_raining"] = wet
    data["y_rain_wet"] = np.where(wet == 1, np.log1p(rng.uniform(0.2, 3.0, n)), np.nan)
    return pl.DataFrame(data).with_columns(
        pl.when(pl.col("y_raining") == 1)
        .then(pl.col("y_rain_wet"))
        .otherwise(None)
        .alias("y_rain_wet")
    )


def test_statistical_models_registered() -> None:
    _ = model.statistical
    keys = ModelRegistry.list_keys(family="statistical")
    assert "fourier_ols_v1_series" in keys
    assert "prophet_v1_series" in keys
    assert "fourier_ridge_v2_tab_scaled" in keys
    assert "prophet_exog_v2_tab_scaled" in keys


def test_fourier_ols_fit_predict_save_and_sanity(tmp_path: Path) -> None:
    cfg = load_yaml_config(PROJECT_ROOT / "sample.config.yaml")
    train_df = _synthetic_series(n=120, seed=1)
    val_df = _synthetic_series(n=40, seed=2)
    test_df = _synthetic_series(n=40, seed=3)

    inst = FourierOLSModel()
    inst.fit(train_df, val_df, [], cfg)
    preds = inst.predict(test_df, inst.feature_cols, cfg)
    for tgt in KPI_TARGETS:
        assert tgt in preds
        assert len(preds[tgt]) == test_df.height

    saved = inst.save(tmp_path / "models")
    assert saved.is_file()
    sanity = inst.run_sanity_tests(test_df, inst.feature_cols, cfg, saved_path=saved)
    assert sanity == {
        "finite_predictions": True,
        "physical_bounds": True,
        "pickle_reload_parity": True,
    }


def test_prophet_frame_shifts_horizon_by_24h() -> None:
    df = _synthetic_series(n=5, seed=9)
    pdf = _to_prophet_frame(df, ["aqi", "temp"], target="y_aqi", horizon_hours=24)
    assert list(pdf.columns) == ["aqi", "temp", "y", "ds"]
    assert str(pdf["ds"].iloc[0]) == "2026-01-02 00:00:00"


def test_fourier_ridge_delta_fit_predict_save_and_sanity(tmp_path: Path) -> None:
    cfg = load_yaml_config(PROJECT_ROOT / "sample.config.yaml")
    train_df = _synthetic_series(n=400, seed=11).with_columns(
        (pl.col("y_aqi") - pl.col("aqi")).alias("yd_aqi"),
        (pl.col("y_temp") - pl.col("temp")).alias("yd_temp"),
        pl.lit(1.0).alias("wind_recency_weight"),
    )
    val_df = _synthetic_series(n=60, seed=12).with_columns(
        (pl.col("y_aqi") - pl.col("aqi")).alias("yd_aqi"),
        (pl.col("y_temp") - pl.col("temp")).alias("yd_temp"),
        pl.lit(1.0).alias("wind_recency_weight"),
    )
    test_df = _synthetic_series(n=60, seed=13).with_columns(
        (pl.col("y_aqi") - pl.col("aqi")).alias("yd_aqi"),
        (pl.col("y_temp") - pl.col("temp")).alias("yd_temp"),
        pl.lit(1.0).alias("wind_recency_weight"),
    )
    fcols = [
        "aqi",
        "pm25",
        "temp",
        "humidity",
        "pressure",
        "wind_speed",
        "wind_u",
        "wind_v",
        "rain_mm",
        "cloud_cover",
        "uv_index",
    ]
    inst = FourierRidgeDeltaModel()
    inst.fit(train_df, val_df, fcols, cfg, raw_train_df=train_df, raw_val_df=val_df)
    preds = inst.predict(test_df, fcols, cfg, raw_df=test_df)
    for tgt in KPI_TARGETS:
        assert tgt in preds
        assert len(preds[tgt]) == test_df.height
    saved = inst.save(tmp_path / "models")
    sanity = inst.run_sanity_tests(
        test_df, fcols, cfg, saved_path=saved, raw_test_df=test_df
    )
    assert sanity == {
        "finite_predictions": True,
        "physical_bounds": True,
        "pickle_reload_parity": True,
    }
