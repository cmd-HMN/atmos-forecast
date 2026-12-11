from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl
import pytest

import model.baseline
from atmos import model as atmos_model
from common.config import PROJECT_ROOT, load_yaml_config
from common.exceptions import DataMissingError
from model.core.data import KPI_TARGETS
from model.registry import ModelRegistry, load_champion, predict_latest
from tests.model.test_model import _synthetic_split


def _build_fixture_workspace(tmp_path: Path) -> dict[str, Any]:
    cfg = load_yaml_config(PROJECT_ROOT / "sample.config.yaml")
    cfg = {
        **cfg,
        "paths": {
            **cfg["paths"],
            "processed_dir": "dataset/processed",
            "models_dir": "models",
        },
        "models": {**cfg.get("models", {}), "cv_splits": 2},
        "time": {**cfg.get("time", {}), "embargo_hours": 1, "horizon_hours": 24},
    }

    train_df, feat_cols = _synthetic_split(n=60, seed=1)
    val_df, _ = _synthetic_split(n=20, seed=2)
    test_df, _ = _synthetic_split(n=10, seed=3)

    base_dt = datetime(2026, 12, 8, 12, 0, tzinfo=UTC)
    times = [base_dt + timedelta(hours=i) for i in range(test_df.height)]
    test_df = test_df.with_columns(pl.Series("time", times))

    proc_dir = tmp_path / "dataset" / "processed"
    for split_name, frame in (("train", train_df), ("val", val_df), ("test", test_df)):
        sdir = proc_dir / "splits" / split_name
        sdir.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(sdir / f"tab_scaled_{split_name}.parquet")
        frame.write_parquet(sdir / f"tab_raw_{split_name}.parquet")

    (proc_dir / "manifest.json").write_text(
        json.dumps({"feature_cols": feat_cols, "target_cols": KPI_TARGETS}),
        encoding="utf-8",
    )

    _ = model.baseline
    inst = ModelRegistry.create("linear_v4_tab_scaled")
    inst.fit(train_df, val_df, feat_cols, cfg)
    saved_path = inst.save(tmp_path / "models")
    champion_meta = {
        "registry_key": inst.registry_key(),
        "family": inst.family,
        "dataset_variant": inst.dataset_variant,
        "artifact_path": str(saved_path.relative_to(tmp_path)),
    }
    (tmp_path / "models" / "baseline" / "champion.json").write_text(
        json.dumps(champion_meta),
        encoding="utf-8",
    )
    return cfg


def test_load_champion_and_predict_latest(tmp_path: Path) -> None:
    cfg = _build_fixture_workspace(tmp_path)

    loaded = load_champion(cfg=cfg, root=tmp_path)
    assert loaded["registry_key"] == "linear_v4_tab_scaled"
    assert loaded["dataset_variant"] == "tab_scaled"
    assert loaded["model"].registry_key() == "linear_v4_tab_scaled"

    result = predict_latest(cfg=cfg, root=tmp_path, split="test")
    assert result["registry_key"] == "linear_v4_tab_scaled"
    assert result["horizon_hours"] == 24
    assert result["issue_time_utc"] == "2026-12-08T21:00:00+00:00"
    assert result["forecast_time_utc"] == "2026-12-09T21:00:00+00:00"
    assert len(result["hourly"]) == 10
    for target in KPI_TARGETS:
        assert target in result["predictions"]
        assert isinstance(result["predictions"][target], float)


def test_load_champion_missing_raises(tmp_path: Path) -> None:
    cfg = load_yaml_config(PROJECT_ROOT / "sample.config.yaml")
    with pytest.raises(DataMissingError):
        load_champion(cfg=cfg, root=tmp_path)


def test_atmos_model_exposes_inference_functions() -> None:
    assert callable(atmos_model.load_champion)
    assert callable(atmos_model.predict_latest)
