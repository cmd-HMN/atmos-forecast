from __future__ import annotations

from pathlib import Path
from typing import Any

from atmos import data as atmos_data
from atmos import load_yaml_config
from atmos import model as atmos_model
from atmos import preprocess as atmos_preprocess
from tools.common.ledger import append_forecasts, sync_ledger_to_store
from tools.common.schemas import ForecastRecord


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


def load_champion_model(config_path: Path | None = None) -> dict[str, Any]:
    # TODO: Implement via `atmos.model.load_champion(cfg)` once `model/registry/inference.py` is added.
    raise NotImplementedError(
        f"load_champion_model pending model/registry/inference.py (config_path={config_path})"
    )


def predict_24h_forecast(config_path: Path | None = None) -> dict[str, Any]:
    # TODO: Implement via `atmos.model.predict_latest(cfg)` once `model/registry/inference.py` is added.
    raise NotImplementedError(
        f"predict_24h_forecast pending model/registry/inference.py (config_path={config_path})"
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
