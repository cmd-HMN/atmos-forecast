from __future__ import annotations

import importlib
import importlib.util
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from common.config import PROJECT_ROOT, load_yaml_config
from common.exceptions import DataMissingError
from model.core.base import BaseModel
from model.core.data import load_splits, resolve_models_dir, resolve_processed_dir
from model.registry.registry import ModelRegistry


def _register_builtin_families() -> None:
    importlib.import_module("model.baseline")
    importlib.import_module("model.statistical")
    importlib.import_module("model.deep")
    importlib.import_module("model.gbdt")
    importlib.import_module("model.hybrid")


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


def deep_available() -> bool:
    return importlib.util.find_spec("torch") is not None


def gbdt_available() -> bool:
    return (
        importlib.util.find_spec("lightgbm") is not None
        or importlib.util.find_spec("xgboost") is not None
    )


def _resolve_champion_family(models_dir: Path, family: str) -> str:
    if family != "auto":
        return family
    best_family = "baseline"
    best_gain = float("-inf")
    for cand in ("baseline", "statistical", "deep", "gbdt", "hybrid"):
        if cand == "deep" and not deep_available():
            continue
        if cand == "gbdt" and not gbdt_available():
            continue
        champ_path = models_dir / cand / "champion.json"
        if not champ_path.is_file():
            continue
        meta = json.loads(champ_path.read_text(encoding="utf-8"))
        gain = float(meta.get("val_rmse_gain_pct", meta.get("mean_rmse_gain_pct", float("-inf"))))
        if gain > best_gain:
            best_gain = gain
            best_family = cand
    return best_family


def load_champion(
    cfg: dict[str, Any] | Path | None = None,
    family: str = "auto",
    root: Path | None = None,
) -> dict[str, Any]:
    resolved_cfg = _resolve_config(cfg)
    base_root = root or PROJECT_ROOT
    models_dir = resolve_models_dir(resolved_cfg, root=base_root)
    resolved_family = _resolve_champion_family(models_dir, family)
    champion_path = models_dir / resolved_family / "champion.json"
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
    for extra_attr in ("delta_targets", "target_regressors", "top_k"):
        if extra_attr in bundle and hasattr(inst, extra_attr):
            setattr(inst, extra_attr, bundle[extra_attr])

    return {
        "registry_key": registry_key,
        "family": str(champion_meta.get("family", resolved_family)),
        "dataset_variant": str(
            champion_meta.get("dataset_variant", inst.dataset_variant)
        ),
        "artifact_path": str(artifact_path),
        "feature_cols": list(inst.feature_cols),
        "champion_meta": champion_meta,
        "bundle": bundle,
        "model": inst,
    }


def _load_inference_frames(
    variant: str,
    cfg: dict[str, Any],
    base_root: Path,
    split: str,
    horizon_steps: int,
) -> tuple[Any, Any]:
    import numpy as np
    import polars as pl

    proc_dir = resolve_processed_dir(cfg, root=base_root)
    if variant == "hybrid":
        bundle: dict[str, Any] = {}
        for sub in ("tab_raw", "tab_scaled", "series", "seq"):
            if sub == "seq" and not deep_available():
                continue
            try:
                sub_df, _ = _load_inference_frames(
                    variant=sub,
                    cfg=cfg,
                    base_root=base_root,
                    split=split,
                    horizon_steps=horizon_steps,
                )
                bundle[sub] = sub_df
            except DataMissingError:
                continue
        if "tab_raw" not in bundle:
            raise DataMissingError("Hybrid inference requires tab_raw split/inference frame.")
        return bundle, bundle["tab_raw"]

    if variant == "seq":
        infer_seq_file = proc_dir / "inference_seq.npz"
        if split in ("live", "test") and infer_seq_file.is_file():
            seq_obj = dict(np.load(infer_seq_file, allow_pickle=True))
            if len(seq_obj["X"]) > 0:
                steps = max(1, min(int(horizon_steps), len(seq_obj["X"])))
                window_seq = {
                    k: (v[-steps:] if k in ("X", "times") else v)
                    for k, v in seq_obj.items()
                }
                return window_seq, None
        splits, _, _ = load_splits("seq", cfg, root=base_root)
        if split not in splits:
            raise DataMissingError(
                f"Unknown split '{split}'; expected train, val, or test"
            )
        seq_obj = splits[split]
        if len(seq_obj["X"]) == 0:
            raise DataMissingError(f"Split '{split}' is empty for variant 'seq'")
        steps = max(1, min(int(horizon_steps), len(seq_obj["X"])))
        window_seq = {
            k: (
                v[-steps:]
                if k in ("X", "times", "y_scaled", "y_raw", "y_raining", "y_rain_wet")
                else v
            )
            for k, v in seq_obj.items()
        }
        return window_seq, None

    infer_map = {
        "tab_raw": "inference_raw.parquet",
        "tab_scaled": "inference_scaled.parquet",
        "series": "inference_series.parquet",
    }
    infer_file = proc_dir / infer_map.get(variant, "inference_scaled.parquet")
    infer_raw_file = proc_dir / "inference_raw.parquet"
    if split in ("live", "test") and infer_file.is_file():
        df = pl.read_parquet(infer_file)
        if df.height > 0:
            steps = max(1, min(int(horizon_steps), df.height))
            window_df = df.tail(steps)
            raw_window_df = (
                pl.read_parquet(infer_raw_file).tail(steps)
                if variant != "tab_raw" and infer_raw_file.is_file()
                else None
            )
            return window_df, raw_window_df

    splits, _, _ = load_splits(variant, cfg, root=base_root)
    if split not in splits:
        raise DataMissingError(f"Unknown split '{split}'; expected train, val, or test")
    df = splits[split]
    if df.height == 0:
        raise DataMissingError(f"Split '{split}' is empty for variant '{variant}'")
    steps = max(1, min(int(horizon_steps), df.height))
    window_df = df.tail(steps)
    raw_window_df = None
    if variant != "tab_raw":
        raw_splits, _, _ = load_splits("tab_raw", cfg, root=base_root)
        raw_window_df = raw_splits[split].tail(steps)
    return window_df, raw_window_df


def predict_latest(
    cfg: dict[str, Any] | Path | None = None,
    family: str = "auto",
    root: Path | None = None,
    split: str = "test",
    horizon_steps: int = 24,
) -> dict[str, Any]:
    resolved_cfg = _resolve_config(cfg)
    base_root = root or PROJECT_ROOT
    loaded = load_champion(cfg=resolved_cfg, family=family, root=base_root)
    inst: BaseModel = loaded["model"]
    variant = str(loaded["dataset_variant"])
    feature_cols: list[str] = list(loaded["feature_cols"])

    window_df, raw_window_df = _load_inference_frames(
        variant=variant,
        cfg=resolved_cfg,
        base_root=base_root,
        split=split,
        horizon_steps=horizon_steps,
    )
    raw_preds = inst.predict(
        window_df,
        feature_cols,
        resolved_cfg,
        raw_df=raw_window_df,
    )
    first_arr = next(iter(raw_preds.values()))
    steps = len(first_arr)
    horizon_hours = int(resolved_cfg.get("time", {}).get("horizon_hours", 24))
    if variant == "hybrid" and isinstance(window_df, dict):
        time_df = window_df["tab_raw"].tail(steps)
        times_seq = None
        has_time = "time" in time_df.columns
        window_for_time: Any = time_df
    elif isinstance(window_df, dict):
        times_seq = window_df.get("times")
        has_time = times_seq is not None and len(times_seq) >= steps
        if has_time and times_seq is not None:
            times_seq = times_seq[-steps:]
        window_for_time = window_df
    else:
        times_seq = None
        has_time = "time" in window_df.columns
        window_for_time = window_df.tail(steps)
    base_now = datetime.now(UTC)

    hourly: list[dict[str, Any]] = []
    for idx in range(steps):
        if has_time:
            raw_t = (
                times_seq[idx]
                if times_seq is not None
                else window_for_time["time"][idx]
            )
            issue_dt = _format_utc(raw_t)
        else:
            issue_dt = base_now - timedelta(hours=steps - 1 - idx)
        forecast_dt = issue_dt + timedelta(hours=horizon_hours)
        row_preds = {
            target: round(float(arr[idx]), 4) for target, arr in raw_preds.items()
        }
        hourly.append(
            {
                "issue_time_utc": issue_dt.isoformat(),
                "forecast_time_utc": forecast_dt.isoformat(),
                "predictions": row_preds,
            }
        )

    latest_entry = hourly[-1]
    return {
        "registry_key": str(loaded["registry_key"]),
        "family": str(loaded["family"]),
        "dataset_variant": variant,
        "issue_time_utc": latest_entry["issue_time_utc"],
        "forecast_time_utc": latest_entry["forecast_time_utc"],
        "horizon_hours": horizon_hours,
        "predictions": dict(latest_entry["predictions"]),
        "hourly": hourly,
    }
