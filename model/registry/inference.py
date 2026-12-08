from __future__ import annotations

import importlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from common.config import PROJECT_ROOT, load_yaml_config
from common.exceptions import DataMissingError
from model.core.base import BaseModel
from model.core.data import load_splits, resolve_models_dir
from model.registry.registry import ModelRegistry


def _register_builtin_families() -> None:
    importlib.import_module("model.baseline")


def _resolve_config(
    cfg: dict[str, Any] | Path | None = None,
) -> dict[str, Any]:
    if isinstance(cfg, dict):
        return cfg
    return load_yaml_config(cfg)


def _format_utc(value: Any) -> datetime:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)
    text = str(value).strip().replace("Z", "+00:00")
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def load_champion(
    cfg: dict[str, Any] | Path | None = None,
    family: str = "baseline",
    root: Path | None = None,
) -> dict[str, Any]:
    resolved_cfg = _resolve_config(cfg)
    base_root = root or PROJECT_ROOT
    models_dir = resolve_models_dir(resolved_cfg, root=base_root)
    champion_path = models_dir / family / "champion.json"
    if not champion_path.is_file():
        raise DataMissingError(
            f"Missing champion manifest: {champion_path}; run `uv run atmos model` first."
        )

    champion_meta = json.loads(champion_path.read_text(encoding="utf-8"))
    registry_key = str(champion_meta["registry_key"])
    artifact_rel = Path(str(champion_meta["artifact_path"]))
    artifact_path = (
        artifact_rel if artifact_rel.is_absolute() else base_root / artifact_rel
    )
    if not artifact_path.is_file():
        raise DataMissingError(f"Missing champion artifact: {artifact_path}")

    _register_builtin_families()
    inst = ModelRegistry.create(registry_key)
    bundle = BaseModel.load_bundle(artifact_path)
    inst.models = bundle["models"]
    inst.feature_cols = list(bundle["feature_cols"])
    inst.rain_threshold = bundle.get("rain_threshold")
    inst.clip_bounds = bool(bundle.get("clip_bounds", True))
    inst.cv_summary = list(bundle.get("cv_summary", []))
    inst.metrics = dict(bundle.get("metrics", {}))

    return {
        "registry_key": registry_key,
        "family": str(champion_meta.get("family", family)),
        "dataset_variant": str(
            champion_meta.get("dataset_variant", inst.dataset_variant)
        ),
        "artifact_path": str(artifact_path),
        "feature_cols": list(inst.feature_cols),
        "champion_meta": champion_meta,
        "bundle": bundle,
        "model": inst,
    }


def predict_latest(
    cfg: dict[str, Any] | Path | None = None,
    family: str = "baseline",
    root: Path | None = None,
    split: str = "test",
) -> dict[str, Any]:
    resolved_cfg = _resolve_config(cfg)
    base_root = root or PROJECT_ROOT
    loaded = load_champion(cfg=resolved_cfg, family=family, root=base_root)
    inst: BaseModel = loaded["model"]
    variant = str(loaded["dataset_variant"])
    feature_cols: list[str] = list(loaded["feature_cols"])

    splits, _, _ = load_splits(variant, resolved_cfg, root=base_root)
    if split not in splits:
        raise DataMissingError(f"Unknown split '{split}'; expected train, val, or test")
    df = splits[split]
    if df.height == 0:
        raise DataMissingError(f"Split '{split}' is empty for variant '{variant}'")
    latest_df = df.tail(1)

    raw_latest_df = None
    if variant != "tab_raw":
        raw_splits, _, _ = load_splits("tab_raw", resolved_cfg, root=base_root)
        raw_latest_df = raw_splits[split].tail(1)

    raw_preds = inst.predict(
        latest_df,
        feature_cols,
        resolved_cfg,
        raw_df=raw_latest_df,
    )
    predictions = {target: round(float(arr[0]), 4) for target, arr in raw_preds.items()}

    horizon_hours = int(resolved_cfg.get("time", {}).get("horizon_hours", 24))
    if "time" in latest_df.columns:
        issue_dt = _format_utc(latest_df["time"][0])
    else:
        issue_dt = datetime.now(UTC)
    forecast_dt = issue_dt + timedelta(hours=horizon_hours)

    return {
        "registry_key": str(loaded["registry_key"]),
        "family": str(loaded["family"]),
        "dataset_variant": variant,
        "issue_time_utc": issue_dt.isoformat(),
        "forecast_time_utc": forecast_dt.isoformat(),
        "horizon_hours": horizon_hours,
        "predictions": predictions,
    }
