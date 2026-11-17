from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
from typing import Any
from dotenv import load_dotenv
import pandas as pd
from data.core.exceptions import DataValidationError

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

def _load_env_secret() -> str:
    load_dotenv(PROJECT_ROOT / ".env")
    return os.getenv("OPEN_METEO_API_KEY") or os.getenv("OMT") or ""

def _validate_env_values(lat: float, lon: float, tz: str) -> None:
    if not tz:
        raise DataValidationError("Missing TZ environment variable")
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        raise DataValidationError(f"Coordinates out of bounds: {lat}, {lon}")

def _api_config() -> dict[str, str]:
    aq_default = "https://air-quality-api.open-meteo.com/v1"
    arch_default = "https://archive-api.open-meteo.com/v1"
    hist_default = "https://historical-forecast-api.open-meteo.com/v1"
    return {
        "forecast_base": os.getenv("BASE_OM", "https://api.open-meteo.com/v1"),
        "aq_base": os.getenv("AQ_BASE", aq_default),
        "archive_base": os.getenv("ARCH_BASE", arch_default),
        "historical_forecast_base": os.getenv(
            "HIST_FORECAST_BASE", hist_default
        ),
    }

def _history_config() -> dict[str, Any]:
    years_env = os.getenv("YEARS")
    return {
        "start": os.getenv("START_DATE", "2022-08-01"),
        "end_lag_days": int(os.getenv("END_LAG_DAYS", "5")),
        "years": int(years_env) if years_env and years_env.isdigit() else None,
    }

def load_config(_path: Path | None = None) -> dict[str, Any]:
    load_dotenv(PROJECT_ROOT / ".env")
    lat_val, lon_val = os.getenv("LAT"), os.getenv("LON")
    if not lat_val or not lon_val:
        raise DataValidationError("Missing LAT or LON in .env")
    lat, lon = float(lat_val), float(lon_val)
    tz = os.getenv("TZ", "UTC")
    _validate_env_values(lat, lon, tz)
    loc = {
        "name": os.getenv("CITY", "unknown"),
        "lat": lat,
        "lon": lon,
        "tz": tz,
    }
    return {
        "location": loc,
        "paths": {"dataset_dir": os.getenv("DATASET_DIR", "dataset")},
        "api": _api_config(),
        "history": _history_config(),
    }

def get_api_key() -> str:
    return _load_env_secret()

def resolve_history_dates(
    start: str | None,
    end: str | None,
    years: int | None,
    default_start: str,
    lag_days: int,
) -> tuple[str, str]:
    now_utc = datetime.now(timezone.utc)
    calc_end = (now_utc - timedelta(days=lag_days)).strftime("%Y-%m-%d")
    final_end = end or calc_end
    if start and years:
        dt_start = pd.to_datetime(start)
        offset_end = (
            dt_start + pd.DateOffset(years=years)
        ).strftime("%Y-%m-%d")
        return start, min(final_end, offset_end)
    if start:
        return start, final_end
    if years:
        dt_end = pd.to_datetime(final_end)
        calc_start = (
            dt_end - pd.DateOffset(years=years)
        ).strftime("%Y-%m-%d")
        return calc_start, final_end
    return default_start, final_end
