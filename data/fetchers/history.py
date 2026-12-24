from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

from common.eta import ETATracker
from common.logging import log_exception
from data.core.config import get_api_key, load_config, resolve_history_dates
from data.core.exceptions import DataValidationError
from data.core.http import _common_params, _get, _reverse_name, resolve_location_name
from data.scheme.schema import expected_columns, hist_fields, hist_rename
from data.storage.paths import get_history_path, purge_stale_location_files, save_csv

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)


def _validate_history_payload(w: dict, a: dict) -> None:
    if "hourly" not in w or not w["hourly"].get("time"):
        raise DataValidationError("Missing hourly data in weather archive")
    if "hourly" not in a or not a["hourly"].get("time"):
        raise DataValidationError("Missing hourly data in air quality archive")
    if len(w["hourly"]["time"]) != len(a["hourly"]["time"]):
        raise DataValidationError("Length mismatch between weather and air")


def _warn_nan_share(df: pd.DataFrame) -> None:
    for col, share in df.isna().mean().items():
        if share > 0.0:
            logger.warning(f"Column '{col}' NaN share: {share:.2%}")


def _validate_history_columns(df: pd.DataFrame) -> None:
    missing = [c for c in expected_columns("history") if c not in df.columns]
    if missing:
        raise DataValidationError(f"Missing history columns: {missing}")


def _format_iso_time(val: str, tz: ZoneInfo) -> str:
    dt = datetime.fromisoformat(str(val))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=tz)
    else:
        dt = dt.astimezone(tz)
    return dt.isoformat()


def _build_history_df(
    w: dict, a: dict, lat: float, lon: float, name: str, tz: str = "UTC"
) -> pd.DataFrame:
    import pandas as pd

    df_w, df_a = pd.DataFrame(w["hourly"]), pd.DataFrame(a["hourly"])
    df = df_w.merge(df_a, on="time", how="outer")
    tz_info = ZoneInfo(tz)
    df["time"] = df["time"].map(lambda v: _format_iso_time(v, tz_info))
    df = df.rename(columns=hist_rename())
    df["location"], df["lat"], df["lon"] = name, lat, lon
    if "rain_mm" in df.columns:
        df["raining"] = (df["rain_mm"].fillna(0.0) >= 0.1).astype(int)
    _validate_history_columns(df)
    _warn_nan_share(df)
    return df


def _history_params(
    lat: float, lon: float, tz: str, start: str, end: str, key: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    base = {
        **_common_params(lat, lon, tz, key),
        "start_date": start,
        "end_date": end,
    }
    w_p = {
        **base,
        "wind_speed_unit": "ms",
        "hourly": ",".join(hist_fields("weather")),
    }
    a_p = {**base, "hourly": ",".join(hist_fields("air"))}
    return w_p, a_p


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
    name: str | None = None,
) -> pd.DataFrame:
    logger.info(f"Fetching history ({lat}, {lon}): {start_date} to {end_date}")
    w_p, a_p = _history_params(lat, lon, tz, start_date, end_date, key)
    with ThreadPoolExecutor(max_workers=3) as ex:
        fw = ex.submit(_get, f"{api_base}/archive", w_p)
        fa = ex.submit(_get, f"{aq_base}/air-quality", a_p)
        fn = ex.submit(lambda: name or _reverse_name(lat, lon))
        w_res, a_res, name = fw.result(), fa.result(), fn.result()
    _validate_history_payload(w_res, a_res)
    df = _build_history_df(w_res, a_res, lat, lon, name, tz=tz)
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
    c_years = years if years is not None else cfg["history"].get("years")
    c_start = str(cfg["history"]["start"])
    c_lag = int(cfg["history"]["end_lag_days"])
    f_s, f_e = resolve_history_dates(start, end, c_years, c_start, c_lag)
    return u_lat, u_lon, tz or cfg["location"]["tz"], f_s, f_e


def history(
    lat: float | None = None,
    lon: float | None = None,
    tz: str | None = None,
    start: str | None = None,
    end: str | None = None,
    years: int | None = None,
    cfg_path: Path | None = None,
    use_rich: bool = True,
) -> pd.DataFrame:
    cfg = load_config(cfg_path)
    u_lat, u_lon, u_tz, f_s, f_e = _resolve_history_inputs(
        cfg, lat, lon, tz, start, end, years
    )
    eta = ETATracker(total_steps=2, use_rich=use_rich)
    try:
        with eta:
            with eta.step("Resolving location & history output path..."):
                name = resolve_location_name(cfg["location"], u_lat, u_lon)
                path = get_history_path(name, f_s, f_e)
            with eta.step(f"Fetching & saving history ({f_s} to {f_e})..."):
                purge_stale_location_files(path.parent, name)
                df = fetch_history(
                    u_lat,
                    u_lon,
                    u_tz,
                    f_s,
                    f_e,
                    api_base=cfg["api"]["archive_base"],
                    aq_base=cfg["api"]["aq_base"],
                    key=get_api_key(),
                    out_path=path,
                    name=name,
                )
        logger.info(
            f"History fetch completed in {eta.format_duration(eta.elapsed_seconds())}"
        )
        return df
    except Exception as exc:
        log_exception(logger, exc, context="History fetch failed")
        raise
