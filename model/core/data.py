from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from common.config import PROJECT_ROOT
from common.exceptions import DataMissingError

BINARY_TARGETS: list[str] = ["y_raining"]
FLOAT_LEVEL_TARGETS: list[str] = [
    "y_aqi",
    "y_temp",
    "y_humidity",
    "y_uv_index",
    "y_wind_speed",
    "y_wind_u",
    "y_wind_v",
]
FLOAT_DELTA_TARGETS: list[str] = [
    "yd_aqi",
    "yd_temp",
    "yd_humidity",
    "yd_uv_index",
    "yd_wind_speed",
]
FLOAT_WET_ONLY_TARGETS: list[str] = ["y_rain_wet"]
ALL_REG_TARGETS: list[str] = FLOAT_LEVEL_TARGETS + FLOAT_DELTA_TARGETS
KPI_TARGETS: list[str] = [
    *FLOAT_LEVEL_TARGETS,
    "y_raining",
    "y_rain_wet_mm",
]
DELTA_TO_BASE: dict[str, tuple[str, str]] = {
    "y_aqi": ("yd_aqi", "aqi"),
    "y_temp": ("yd_temp", "temp"),
    "y_humidity": ("yd_humidity", "humidity"),
    "y_uv_index": ("yd_uv_index", "uv_index"),
    "y_wind_speed": ("yd_wind_speed", "wind_speed"),
}


def resolve_processed_dir(
    cfg: dict[str, Any],
    root: Path | None = None,
    download: bool = False,
) -> Path:
    base_root = root or PROJECT_ROOT
    proc_dir = base_root / str(cfg["paths"]["processed_dir"])
    if download or not (proc_dir / "splits").is_dir():
        from data.storage.hopsworks import pull_dataset

        pull_dataset(subdirs=["processed"], local_dir=base_root / "dataset")
    if not (proc_dir / "manifest.json").is_file():
        raise DataMissingError(
            f"Missing {proc_dir / 'manifest.json'}; run `uv run preprocess` first."
        )
    return proc_dir


def resolve_models_dir(cfg: dict[str, Any], root: Path | None = None) -> Path:
    base_root = root or PROJECT_ROOT
    return base_root / str(cfg.get("paths", {}).get("models_dir", "models"))


def load_manifest(proc_dir: Path) -> dict[str, Any]:
    return json.loads((proc_dir / "manifest.json").read_text(encoding="utf-8"))


def load_persistence_baseline(proc_dir: Path) -> dict[str, dict[str, dict[str, float]]]:
    path = proc_dir / "baseline_metrics.json"
    if not path.is_file():
        raise DataMissingError(f"Missing {path}; run `uv run preprocess` first.")
    return json.loads(path.read_text(encoding="utf-8"))


def _read_split_file(splits_dir: Path, variant: str, split: str) -> Any:
    sdir = splits_dir / split
    if variant == "seq":
        return dict(np.load(sdir / f"seq_{split}.npz", allow_pickle=True))
    path = sdir / f"{variant}_{split}.parquet"
    if not path.is_file():
        raise DataMissingError(f"Missing split file: {path}")
    return pl.read_parquet(path)


def load_splits(
    variant: str,
    cfg: dict[str, Any],
    root: Path | None = None,
    download: bool = False,
) -> tuple[dict[str, Any], list[str], list[str]]:
    proc_dir = resolve_processed_dir(cfg, root=root, download=download)
    manifest = load_manifest(proc_dir)
    splits_dir = proc_dir / "splits"
    splits = {
        name: _read_split_file(splits_dir, variant, name)
        for name in ("train", "val", "test")
    }
    if "feature_cols" in manifest and "target_cols" in manifest:
        return splits, list(manifest["feature_cols"]), list(manifest["target_cols"])
    tr_split = splits["train"]
    if isinstance(tr_split, dict):
        fcols = [str(c) for c in tr_split.get("feature_cols", [])]
        tcols = [str(c) for c in tr_split.get("target_cols", FLOAT_LEVEL_TARGETS)]
        return splits, fcols, tcols
    fcols = [
        c
        for c in tr_split.columns
        if c not in ("time", "wind_recency_weight")
        and not c.startswith("y_")
        and not c.startswith("yd_")
    ]
    tcols = [c for c in tr_split.columns if c.startswith("y_") or c.startswith("yd_")]
    return splits, fcols, tcols
