import calendar
import os
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from data.core.exceptions import DataValidationError

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def _load_env_secret() -> str:
    load_dotenv(PROJECT_ROOT / ".env")
    return os.getenv("OPEN_METEO_API_KEY") or os.getenv("OMT") or ""


def _load_yaml_file(path: Path | None) -> dict[str, Any]:
    cfg_path = path if path is not None else DEFAULT_CONFIG_PATH
    if not cfg_path.is_file():
        return {}
    with cfg_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _validate_env_values(lat: float, lon: float, tz: str) -> None:
    if not tz:
        raise DataValidationError("Missing TZ environment variable")
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        raise DataValidationError(f"Coordinates out of bounds: {lat}, {lon}")


def _api_config(yaml_api: dict[str, Any]) -> dict[str, str]:
    aq_default = yaml_api.get("aq_base", "https://air-quality-api.open-meteo.com/v1")
    arch_default = yaml_api.get("archive_base", "https://archive-api.open-meteo.com/v1")
    hist_default = yaml_api.get(
        "historical_forecast_base", "https://historical-forecast-api.open-meteo.com/v1"
    )
    forecast_default = yaml_api.get("forecast_base", "https://api.open-meteo.com/v1")
    return {
        "forecast_base": os.getenv("BASE_OM") or forecast_default,
        "aq_base": os.getenv("AQ_BASE") or aq_default,
        "archive_base": os.getenv("ARCH_BASE") or arch_default,
        "historical_forecast_base": os.getenv("HIST_FORECAST_BASE") or hist_default,
    }


def _history_config(yaml_hist: dict[str, Any]) -> dict[str, Any]:
    years_env = os.getenv("YEARS")
    yaml_years = yaml_hist.get("years")
    years = int(years_env) if years_env and years_env.isdigit() else yaml_years
    return {
        "start": os.getenv("START_DATE") or str(yaml_hist.get("start", "2022-08-01")),
        "end_lag_days": int(
            os.getenv("END_LAG_DAYS", str(yaml_hist.get("end_lag_days", 5)))
        ),
        "years": int(years) if years is not None else None,
    }


def load_config(path: Path | None = None) -> dict[str, Any]:
    load_dotenv(PROJECT_ROOT / ".env")
    raw_yaml = _load_yaml_file(path)
    yaml_loc = raw_yaml.get("location", {})
    yaml_paths = raw_yaml.get("paths", {})

    lat_val = os.getenv("LAT")
    lon_val = os.getenv("LON")
    if lat_val is None:
        lat_val = yaml_loc.get("lat")
    if lon_val is None:
        lon_val = yaml_loc.get("lon")
    if lat_val is None or lon_val is None or str(lat_val) == "" or str(lon_val) == "":
        raise DataValidationError("Missing LAT or LON in .env or config.yaml")

    lat, lon = float(lat_val), float(lon_val)
    tz_env = os.getenv("TZ")
    tz = tz_env if tz_env is not None else str(yaml_loc.get("tz", "UTC"))
    _validate_env_values(lat, lon, tz)
    loc = {
        "name": os.getenv("CITY") or str(yaml_loc.get("name", "unknown")),
        "lat": lat,
        "lon": lon,
        "tz": tz,
    }
    return {
        "location": loc,
        "paths": {
            "dataset_dir": os.getenv("DATASET_DIR")
            or str(yaml_paths.get("dataset_dir", "dataset"))
        },
        "api": _api_config(raw_yaml.get("api", {})),
        "history": _history_config(raw_yaml.get("history", {})),
    }


def get_api_key() -> str:
    return _load_env_secret()


def _shift_years(date_str: str, delta_years: int) -> str:
    dt = date.fromisoformat(date_str[:10])
    target_year = dt.year + delta_years
    max_day = calendar.monthrange(target_year, dt.month)[1]
    return dt.replace(year=target_year, day=min(dt.day, max_day)).isoformat()


def resolve_history_dates(
    start: str | None,
    end: str | None,
    years: int | None,
    default_start: str,
    lag_days: int,
) -> tuple[str, str]:
    now_utc = datetime.now(UTC)
    calc_end = (now_utc - timedelta(days=lag_days)).strftime("%Y-%m-%d")
    final_end = end or calc_end
    if start and years:
        offset = _shift_years(start, years)
        final_start, final_end = start, min(final_end, offset)
    elif start:
        final_start = start
    elif years:
        final_start = _shift_years(final_end, -years)
    else:
        final_start = default_start
    if final_start > final_end:
        raise DataValidationError("Start date is after end date")
    return final_start, final_end
