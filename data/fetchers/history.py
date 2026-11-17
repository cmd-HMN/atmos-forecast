import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd

from data.core.config import get_api_key, load_config, resolve_history_dates
from data.core.exceptions import DataValidationError
from data.core.http import _common_params, _get, _reverse_name
from data.core.log import console
from data.storage.paths import get_history_path, save_csv

logger = logging.getLogger(__name__)


def _validate_history_payload(w: dict, a: dict) -> None:

    if "hourly" not in w or not w["hourly"].get("time"):
        raise DataValidationError("Missing or empty hourly data in weather archive")

    if "hourly" not in a or not a["hourly"].get("time"):
        raise DataValidationError("Missing or empty hourly data in air quality archive")

    if len(w["hourly"]["time"]) != len(a["hourly"]["time"]):
        raise DataValidationError("Length mismatch between weather and air quality")


def _warn_nan_share(df: pd.DataFrame) -> None:
    for col, share in df.isna().mean().items():
        if share > 0.0:
            logger.warning(f"Column '{col}' NaN share: {share:.2%}")


def _build_history_df(w_data: dict, a_data: dict, lat: float, lon: float, name: str) -> pd.DataFrame:

    df_w = pd.DataFrame(w_data["hourly"])
    df_a = pd.DataFrame(a_data["hourly"])
    df = df_w.merge(df_a, on="time", how="outer")

    rename_cols = {
        "temperature_2m": "temp",
        "relative_humidity_2m": "humidity",
        "pressure_msl": "pressure",
        "wind_speed_10m": "wind_speed",
        "wind_direction_10m": "wind_deg",
        "precipitation": "rain_mm",
        "us_aqi": "aqi",
        "pm2_5": "pm25",
    }

    df = df.rename(columns=rename_cols)
    df["location"] = name
    df["lat"] = lat
    df["lon"] = lon

    if "rain_mm" in df.columns:
        df["raining"] = (df["rain_mm"].fillna(0.0) >= 0.1).astype(int)
    _warn_nan_share(df)

    return df


def _history_params(
    lat: float, lon: float, tz: str, start: str, end: str, key: str
) -> tuple[dict[str, Any], dict[str, Any]]:

    base = {**_common_params(lat, lon, tz, key), "start_date": start, "end_date": end}

    w_params = {
        **base,
        "wind_speed_unit": "ms",
        "hourly": "temperature_2m,relative_humidity_2m,pressure_msl,wind_speed_10m,wind_direction_10m,precipitation",
    }
    a_params = {**base, "hourly": "us_aqi,pm2_5,pm10,uv_index"}

    return w_params, a_params


def fetch_history(
    lat: float,
    lon: float,
    tz: str,
    start_date: str,
    end_date: str,
    api_base: str = "https://archive-api.open-meteo.com/v1",
    aq_base: str = "https://air-quality-api.open-meteo.com/v1",
    key: str = "",
    out_path: Path | None = None,
) -> pd.DataFrame:

    logger.info(f"Fetching history for ({lat}, {lon}) from {start_date} to {end_date}")

    w_params, a_params = _history_params(lat, lon, tz, start_date, end_date, key)

    with ThreadPoolExecutor(max_workers=3) as ex:
        fw = ex.submit(_get, f"{api_base}/archive", w_params)
        fa = ex.submit(_get, f"{aq_base}/air-quality", a_params)
        fn = ex.submit(_reverse_name, lat, lon)
        w_res, a_res, name = fw.result(), fa.result(), fn.result()
    _validate_history_payload(w_res, a_res)

    df = _build_history_df(w_res, a_res, lat, lon, name)

    logger.info(f"Fetched {len(df)} historical rows for {name}")

    if out_path:
        save_csv(df, out_path)

    return df


def _resolve_history_inputs(
    cfg: dict[str, Any],
    lat: float | None,
    lon: float | None,
    tz: str | None,
    start: str | None,
    end: str | None,
    years: int | None,
) -> tuple[float, float, str, str, str]:
    u_lat = float(lat if lat is not None else cfg["location"]["lat"])
    u_lon = float(lon if lon is not None else cfg["location"]["lon"])
    u_tz = tz or cfg["location"]["tz"]

    c_years = years if years is not None else cfg["history"].get("years")

    f_start, f_end = resolve_history_dates(
        start, end, c_years, str(cfg["history"]["start"]), int(cfg["history"]["end_lag_days"])
    )

    return u_lat, u_lon, u_tz, f_start, f_end


def run_history(
    lat: float | None = None,
    lon: float | None = None,
    tz: str | None = None,
    start: str | None = None,
    end: str | None = None,
    years: int | None = None,
    cfg_path: Path | None = None,
) -> pd.DataFrame:

    cfg = load_config(cfg_path)
    u_lat, u_lon, u_tz, f_start, f_end = _resolve_history_inputs(cfg, lat, lon, tz, start, end, years)

    with console.status(f"[bold green]Fetching history {f_start} to {f_end}..."):
        name = _reverse_name(u_lat, u_lon)
        path = get_history_path(name, f_start, f_end)
        return fetch_history(
            u_lat,
            u_lon,
            u_tz,
            f_start,
            f_end,
            api_base=cfg["api"]["archive_base"],
            aq_base=cfg["api"]["aq_base"],
            key=get_api_key(),
            out_path=path,
        )
