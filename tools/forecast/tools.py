from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from atmos import data as atmos_data
from atmos import load_yaml_config
from atmos import model as atmos_model
from atmos import preprocess as atmos_preprocess
from tools.common.ledger import append_forecasts, sync_ledger_to_store
from tools.common.schemas import ForecastRecord

logger = logging.getLogger(__name__)
_REPO_ROOT = Path(__file__).resolve().parents[2]

PREDICTION_FAMILIES: tuple[str, ...] = (
    "hybrid",
    "gbdt",
    "deep",
    "statistical",
    "baseline",
)


def fetch_live_observation(
    lat: float | None = None,
    lon: float | None = None,
    tz: str | None = None,
    use_rich: bool = False,
) -> Any:
    return atmos_data.live(lat=lat, lon=lon, tz=tz, use_rich=use_rich)


def sync_dataset_from_store(
    subdirs: list[str] | None = None,
    use_rich: bool = False,
) -> list[Path]:
    return list(atmos_data.pull_dataset(subdirs=subdirs, use_rich=use_rich))


def refresh_processed_features(
    config_path: Path | None = None,
    skew_method: str | None = None,
    fetch_live: bool = False,
    push: bool = False,
    use_rich: bool = False,
) -> dict[str, Any]:
    return dict(
        atmos_preprocess.run_preprocessing(
            stage="all",
            config_path=config_path,
            skew_method=skew_method,
            fetch_live=fetch_live,
            skip_plots=True,
            write_readme=False,
            push=push,
            use_rich=use_rich,
        )
    )


def get_persistence_baseline(
    config_path: Path | None = None,
) -> dict[str, dict[str, dict[str, float]]]:
    cfg = load_yaml_config(config_path)
    proc_dir = Path(cfg["paths"]["processed_dir"])
    return dict(atmos_model.load_persistence_baseline(proc_dir))


def load_champion_model(
    config_path: Path | dict[str, Any] | None = None,
    family: str = "auto",
    root: Path | None = None,
) -> dict[str, Any]:
    return dict(
        atmos_model.load_champion(
            cfg=config_path,
            family=family,
            root=root,
        )
    )


def predict_24h_forecast(
    config_path: Path | dict[str, Any] | None = None,
    family: str = "auto",
    root: Path | None = None,
    split: str = "test",
) -> dict[str, Any]:
    return dict(
        atmos_model.predict_latest(
            cfg=config_path,
            family=family,
            root=root,
            split=split,
        )
    )


def save_forecast_to_ledger(
    records: list[ForecastRecord],
    push: bool = True,
    base_dir: Path | None = None,
) -> Path:
    path = append_forecasts(records, base_dir=base_dir)
    if push:
        sync_ledger_to_store(
            local_dir=base_dir.parent if base_dir is not None else None
        )
    return path


def _predictions_dir(root: Path | None = None, predictions_dir: Path | None = None) -> Path:
    if predictions_dir is not None:
        return predictions_dir
    return (root or _REPO_ROOT) / "dataset" / "predictions"


def write_family_prediction(
    family: str,
    result: dict[str, Any],
    predictions_dir: Path | None = None,
    root: Path | None = None,
) -> Path:
    out_dir = _predictions_dir(root=root, predictions_dir=predictions_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hourly = [
        {
            "issue_time_utc": item.get("issue_time_utc"),
            "forecast_time_utc": item.get("forecast_time_utc"),
            "model_key": result.get("registry_key"),
            "predictions": dict(item.get("predictions", {})),
        }
        for item in list(result.get("hourly", []))
    ]
    payload = {
        "saved_at_utc": datetime.now(UTC).isoformat(),
        "family": str(result.get("family") or family),
        "registry_key": result.get("registry_key"),
        "dataset_variant": result.get("dataset_variant"),
        "issue_time_utc": result.get("issue_time_utc"),
        "forecast_time_utc": result.get("forecast_time_utc"),
        "horizon_hours": result.get("horizon_hours", 24),
        "predictions": dict(result.get("predictions", {})),
        "count": len(hourly),
        "latest": hourly[-1] if hourly else None,
        "hourly": hourly,
    }
    out_path = out_dir / f"{family}.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def load_cached_prediction(
    family: str,
    predictions_dir: Path | None = None,
    root: Path | None = None,
) -> dict[str, Any] | None:
    path = _predictions_dir(root=root, predictions_dir=predictions_dir) / f"{family}.json"
    if not path.is_file():
        return None
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def save_family_predictions(
    families: tuple[str, ...] | list[str] = PREDICTION_FAMILIES,
    config_path: Path | dict[str, Any] | None = None,
    root: Path | None = None,
    predictions_dir: Path | None = None,
    split: str = "test",
    push: bool = False,
    use_rich: bool = False,
) -> dict[str, str]:
    out_dir = _predictions_dir(root=root, predictions_dir=predictions_dir)
    models_root = (root or _REPO_ROOT) / "models"
    saved: dict[str, str] = {}
    for fam in families:
        if not (models_root / fam / "champion.json").is_file():
            continue
        try:
            res = predict_24h_forecast(
                config_path=config_path,
                family=fam,
                root=root,
                split=split,
            )
            path = write_family_prediction(
                family=fam,
                result=res,
                predictions_dir=out_dir,
                root=root,
            )
            saved[fam] = str(path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Skipping prediction cache for family=%s: %s", fam, exc)

    if push and saved:
        atmos_data.push_dataset(
            subdirs=["predictions"],
            local_dir=out_dir.parent,
            use_rich=use_rich,
        )
    return saved
