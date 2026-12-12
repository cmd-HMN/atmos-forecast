from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import numpy as np
import polars as pl
import pytest

import model.baseline
from common.config import PROJECT_ROOT, load_yaml_config
from common.exceptions import ConfigError
from model.baseline.linear import LinearV1Raw, LinearV2ScaledRidge
from model.cli.parser import build_parser
from model.core.base import BaseModel
from model.core.data import ALL_REG_TARGETS, KPI_TARGETS
from model.core.metrics import (
    bounds_from_config,
    clip_predictions,
    compare_against_baseline,
    tune_rain_threshold,
)
from model.registry import ChampionSelector, ModelRegistry


def _synthetic_split(n: int = 120, seed: int = 42) -> tuple[pl.DataFrame, list[str]]:
    rng = np.random.default_rng(seed)
    feat_cols = ["aqi", "temp", "humidity", "uv_index", "wind_speed", "f1", "f2"]
    data: dict[str, Any] = {
        "aqi": np.clip(120.0 + rng.normal(0, 20, n), 10.0, 400.0),
        "temp": np.clip(24.0 + rng.normal(0, 4, n), 0.0, 50.0),
        "humidity": np.clip(60.0 + rng.normal(0, 10, n), 10.0, 95.0),
        "uv_index": np.clip(rng.uniform(0, 10, n), 0.0, 12.0),
        "wind_speed": np.clip(2.0 + rng.normal(0, 0.5, n), 0.1, 15.0),
        "f1": rng.normal(0, 1, n),
        "f2": rng.normal(0, 1, n),
        "wind_recency_weight": np.ones(n, dtype=np.float64),
    }
    data["y_aqi"] = np.clip(data["aqi"] * 0.8 + 20.0 + rng.normal(0, 5, n), 10.0, 450.0)
    data["y_temp"] = data["temp"] + rng.normal(0, 1.0, n)
    data["y_humidity"] = np.clip(data["humidity"] + rng.normal(0, 3.0, n), 5.0, 99.0)
    data["y_uv_index"] = np.clip(data["uv_index"] + rng.normal(0, 0.3, n), 0.0, 12.0)
    data["y_wind_speed"] = np.clip(
        data["wind_speed"] + rng.normal(0, 0.3, n), 0.1, 15.0
    )
    data["y_wind_u"] = rng.normal(0, 1.5, n)
    data["y_wind_v"] = rng.normal(0, 1.5, n)
    wet = (rng.uniform(0, 1, n) < 0.25).astype(np.int8)
    data["y_raining"] = wet
    data["y_rain_wet"] = np.where(wet == 1, np.log1p(rng.uniform(0.2, 4.0, n)), np.nan)
    for col in ("aqi", "temp", "humidity", "uv_index", "wind_speed"):
        data[f"yd_{col}"] = data[f"y_{col}"] - data[col]
    df = pl.DataFrame(data).with_columns(
        pl.when(pl.col("y_raining") == 1)
        .then(pl.col("y_rain_wet"))
        .otherwise(None)
        .alias("y_rain_wet")
    )
    return df, feat_cols


def test_registry__contains_builtin_baselines_and_rejects_non_base() -> None:
    assert model.baseline.LinearV1Raw is LinearV1Raw
    keys = ModelRegistry.list_keys(family="baseline")
    assert {
        "linear_v1_tab_raw",
        "linear_v2_tab_scaled",
        "linear_v3_tab_scaled",
        "linear_v4_tab_scaled",
    } <= set(keys)

    with pytest.raises(TypeError, match="must inherit BaseModel"):
        ModelRegistry.register(cast(Any, dict))

    with pytest.raises(ConfigError, match="Unknown model"):
        ModelRegistry.get("nonexistent_model_v99")


def test_linear_v2__fit_evaluate_save_reload_and_sanity(tmp_path: Path) -> None:
    cfg = load_yaml_config(PROJECT_ROOT / "sample.config.yaml")
    cfg["models"]["cv_splits"] = 3
    tr, feat_cols = _synthetic_split(120, seed=1)
    va, _ = _synthetic_split(60, seed=2)
    te, _ = _synthetic_split(60, seed=3)

    m = LinearV2ScaledRidge()
    assert isinstance(m, BaseModel)
    m.fit(tr, va, feat_cols, cfg)
    assert set(ALL_REG_TARGETS) <= set(m.models.keys())
    assert "y_raining" in m.models and "y_rain_wet" in m.models

    metrics = m.evaluate({"train": tr, "val": va, "test": te}, feat_cols, cfg)
    assert set(KPI_TARGETS) <= set(metrics["test"].keys())

    saved = m.save(tmp_path)
    assert saved == tmp_path / "baseline" / "linear_v2_tab_scaled.pkl"
    assert saved.is_file()

    sanity = m.run_sanity_tests(te, feat_cols, cfg, saved_path=saved)
    assert all(sanity.values())


def test_champion_selector__picks_lowest_rmse_candidate(tmp_path: Path) -> None:
    baseline = {"test": {t: {"rmse": 10.0, "mae": 5.0, "r2": 0.2} for t in KPI_TARGETS}}
    cand_a = {
        "registry_key": "linear_v1_tab_raw",
        "family": "baseline",
        "dataset_variant": "tab_raw",
        "artifact_path": "models/baseline/linear_v1_tab_raw.pkl",
        "metrics": {
            "test": {t: {"rmse": 9.0, "mae": 4.5, "r2": 0.3} for t in KPI_TARGETS}
        },
        "sanity": {
            "finite_predictions": True,
            "physical_bounds": True,
            "pickle_reload_parity": True,
        },
    }
    cand_b = {
        "registry_key": "linear_v4_tab_scaled",
        "family": "baseline",
        "dataset_variant": "tab_scaled",
        "artifact_path": "models/baseline/linear_v4_tab_scaled.pkl",
        "metrics": {
            "test": {t: {"rmse": 7.0, "mae": 3.5, "r2": 0.5} for t in KPI_TARGETS}
        },
        "sanity": {
            "finite_predictions": True,
            "physical_bounds": True,
            "pickle_reload_parity": True,
        },
    }
    selector = ChampionSelector(baseline)
    lb, champ = selector.build_leaderboard([cand_a, cand_b])
    assert lb.height == 3
    assert champ["registry_key"] == "linear_v4_tab_scaled"
    assert champ["mean_rmse_gain_pct"] == 30.0

    lb_path, ch_path = selector.save_reports(tmp_path, lb, champ)
    assert lb_path.is_file() and ch_path.is_file()
    assert selector.last_promoted is True

    worse_challenger = {
        **champ,
        "registry_key": "linear_v1_tab_raw",
        "val_rmse_gain_pct": 10.0,
    }
    selector.save_reports(tmp_path, lb, worse_challenger)
    assert selector.last_promoted is False
    assert '"linear_v4_tab_scaled"' in ch_path.read_text(encoding="utf-8")

    bad_sanity = {
        **champ,
        "registry_key": "bad_sanity_model",
        "val_rmse_gain_pct": 50.0,
        "sanity_pass": False,
    }
    selector.save_reports(tmp_path, lb, bad_sanity)
    assert selector.last_promoted is False
    assert '"linear_v4_tab_scaled"' in ch_path.read_text(encoding="utf-8")

    better_challenger = {
        **champ,
        "registry_key": "new_champion_v5",
        "val_rmse_gain_pct": 42.0,
        "sanity_pass": True,
    }
    selector.save_reports(tmp_path, lb, better_challenger)
    assert selector.last_promoted is True
    assert '"new_champion_v5"' in ch_path.read_text(encoding="utf-8")


def test_metrics_helpers__clip_threshold_and_compare() -> None:
    cfg = load_yaml_config(PROJECT_ROOT / "sample.config.yaml")
    bounds = bounds_from_config(cfg)
    clipped = clip_predictions("y_uv_index", np.array([-2.0, 5.0, 20.0]), bounds)
    assert np.allclose(clipped, np.array([0.0, 5.0, 15.0]))

    y_true = np.array([0, 0, 0, 1, 1])
    probs = np.array([0.05, 0.1, 0.12, 0.4, 0.8])
    thr = tune_rain_threshold(y_true, probs)
    assert 0.12 <= thr <= 0.40

    base = {"test": {"y_aqi": {"rmse": 28.0, "mae": 20.0, "r2": 0.6}}}
    mod = {"test": {"y_aqi": {"rmse": 22.0, "mae": 16.0, "r2": 0.75}}}
    comp = compare_against_baseline(mod, base)
    assert comp.height == 3
    assert comp["improved"].all()


def test_model_cli_parser__parses_flags() -> None:
    args = build_parser().parse_args(
        [
            "--family",
            "baseline",
            "--models",
            "linear_v2_tab_scaled",
            "linear_v4_tab_scaled",
            "--eval-only",
            "--push",
            "--skip-plots",
            "--no-readme",
            "--norich",
        ]
    )
    assert args.family == "baseline"
    assert args.models == ["linear_v2_tab_scaled", "linear_v4_tab_scaled"]
    assert args.eval_only is True
    assert args.push is True
    assert args.skip_plots is True
    assert args.no_readme is True
    assert args.norich is True
