from __future__ import annotations

from pathlib import Path
from typing import Any

from atmos import eda as atmos_eda
from atmos import load_yaml_config
from atmos import model as atmos_model
from tools.common.schemas import DriftEvent

DEFAULT_DRIFT_COLS: list[str] = [
    "aqi",
    "pm25",
    "temp",
    "humidity",
    "wind_speed",
    "uv_index",
    "rain_mm",
]


def run_split_drift_audit(
    cols: list[str] | None = None,
    config_path: Path | None = None,
) -> list[dict[str, Any]]:
    cfg = load_yaml_config(config_path)
    df = atmos_eda.load_raw_dataset(cfg=cfg)
    target_cols = cols or DEFAULT_DRIFT_COLS
    return list(atmos_eda.split_drift_summary(df, target_cols))


def trigger_extra_training(
    family: str = "baseline",
    model_keys: list[str] | None = None,
    config_path: Path | None = None,
    push: bool = True,
    use_rich: bool = False,
) -> dict[str, Any]:
    return dict(
        atmos_model.run_models(
            family=family,
            model_keys=model_keys,
            config_path=config_path,
            push=push,
            skip_plots=True,
            write_readme=False,
            use_rich=use_rich,
        )
    )


def check_live_data_drift(
    window_hours: int = 168,
    psi_threshold: float = 0.2,
    config_path: Path | None = None,
) -> dict[str, Any]:
    # TODO: Implement via `atmos.eda.check_live_drift()` comparing latest live window vs train split (PSI + KS) and log via `log_drift_event()`.
    raise NotImplementedError(
        f"check_live_data_drift pending atmos.eda.check_live_drift (window={window_hours}h, psi={psi_threshold}, cfg={config_path})"
    )


def check_live_model_drift(
    ratio_threshold: float = 1.35,
    config_path: Path | None = None,
) -> dict[str, Any]:
    # TODO: Join matured forecasts from Forecast Ledger against actuals, compare recent RMSE vs champion val RMSE, and log via `log_drift_event()`.
    raise NotImplementedError(
        f"check_live_model_drift pending Forecast Ledger + model drift checker (ratio={ratio_threshold}, cfg={config_path})"
    )


def alert_team_on_drift(events: list[DriftEvent]) -> dict[str, Any]:
    # TODO: Log drift events to Drift Log (Hopsworks) and dispatch team notification (webhook/email/log).
    raise NotImplementedError(
        f"alert_team_on_drift pending Drift Log & notification sink ({len(events)} events)"
    )
