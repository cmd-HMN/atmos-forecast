import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from data.core.config import get_api_key, load_config
from data.core.exceptions import DataValidationError
from data.core.http import _common_params, _get, _reverse_name
from data.core.log import console
from data.storage.paths import append_live_csv, get_live_path

logger = logging.getLogger(__name__)


def _validate_live_payload(w: dict, a: dict) -> None:
    if "current" not in w:
        raise DataValidationError("Missing current field in weather")
    if "current" not in a:
        raise DataValidationError("Missing current field in air quality")


def _extract_rain_prob(w_data: dict) -> float | None:
    try:
        hourly = w_data.get("hourly", {})
        probs = hourly.get("precipitation_probability")
        if probs and len(probs) > 0:
            return float(probs[0])
    except Exception as e:
        logger.warning(f"Failed to parse rain_prob: {e}")
    logger.warning("Optional rain_prob source missing, degrading gracefully")
    return None


def _warn_nan_share(df: pd.DataFrame) -> None:
    for col, share in df.isna().mean().items():
        if share > 0.0:
            logger.warning(f"Live data '{col}' NaN share: {share:.2%}")


def _build_live_record(w: dict, a: dict, lat: float, lon: float, name: str) -> dict:
    cw, ca = w["current"], a["current"]
    iso_time = datetime.fromtimestamp(cw["time"], timezone.utc).isoformat()
    return {
        "time": iso_time,
        "lat": lat,
        "lon": lon,
        "location": name,
        "temp": cw.get("temperature_2m"),
        "humidity": cw.get("relative_humidity_2m"),
        "pressure": cw.get("pressure_msl"),
        "wind_speed": cw.get("wind_speed_10m"),
        "wind_deg": cw.get("wind_direction_10m"),
        "rain_mm": cw.get("rain", 0.0) or 0.0,
        "rain_prob": _extract_rain_prob(w),
        "uv_index": cw.get("uv_index"),
        "aqi": ca.get("us_aqi"),
        "pm25": ca.get("pm2_5"),
        "pm10": ca.get("pm10"),
    }


def _live_params(lat: float, lon: float, tz: str, key: str) -> tuple[dict[str, Any], dict[str, Any]]:
    base = {**_common_params(lat, lon, tz, key), "timeformat": "unixtime"}
    w_curr = "temperature_2m,relative_humidity_2m,pressure_msl,wind_speed_10m,wind_direction_10m,rain,uv_index"
    w_params = {
        **base,
        "current": w_curr,
        "hourly": "precipitation_probability",
        "forecast_hours": 1,
        "wind_speed_unit": "ms",
    }
    a_params = {**base, "current": "us_aqi,pm2_5,pm10"}
    return w_params, a_params


def fetch_live(
    lat: float,
    lon: float,
    tz: str,
    api_base: str = "https://api.open-meteo.com/v1",
    aq_base: str = "https://air-quality-api.open-meteo.com/v1",
    key: str = "",
    out_path: Path | None = None,
) -> pd.DataFrame:
    logger.info(f"Fetching live data for ({lat}, {lon})")
    w_params, a_params = _live_params(lat, lon, tz, key)
    with ThreadPoolExecutor(max_workers=3) as ex:
        fw = ex.submit(_get, f"{api_base}/forecast", w_params)
        fa = ex.submit(_get, f"{aq_base}/air-quality", a_params)
        fn = ex.submit(_reverse_name, lat, lon)
        w_res, a_res, name = fw.result(), fa.result(), fn.result()
    _validate_live_payload(w_res, a_res)
    df = pd.DataFrame([_build_live_record(w_res, a_res, lat, lon, name)])
    _warn_nan_share(df)
    logger.info(f"Live record fetched for {name} at {df['time'].iloc[0]}")
    if out_path:
        return append_live_csv(df, out_path)
    return df


def run_live(
    lat: float | None = None,
    lon: float | None = None,
    tz: str | None = None,
    cfg_path: Path | None = None,
) -> pd.DataFrame:
    cfg = load_config(cfg_path)
    u_lat = float(lat if lat is not None else cfg["location"]["lat"])
    u_lon = float(lon if lon is not None else cfg["location"]["lon"])
    u_tz = tz or cfg["location"]["tz"]
    with console.status("[bold green]Fetching live observation..."):
        name = _reverse_name(u_lat, u_lon)
        path = get_live_path(name)
        return fetch_live(
            u_lat,
            u_lon,
            u_tz,
            api_base=cfg["api"]["forecast_base"],
            aq_base=cfg["api"]["aq_base"],
            key=get_api_key(),
            out_path=path,
        )
