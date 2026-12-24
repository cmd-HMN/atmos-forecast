from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

from common.eta import ETATracker
from common.logging import log_exception
from data.core.config import get_api_key, load_config
from data.core.exceptions import DataValidationError
from data.core.http import _common_params, _get, _reverse_name, resolve_location_name
from data.scheme.schema import (
    expected_columns,
    live_fields,
    live_rename,
)
from data.storage.paths import (
    append_live_csv,
    get_live_path,
    purge_stale_location_files,
)

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)


def _validate_live_payload(w: dict, a: dict) -> None:
    if "current" not in w:
        raise DataValidationError("Missing current field in weather")
    if "current" not in a:
        raise DataValidationError("Missing current field in air quality")


def _warn_nan_share(df: pd.DataFrame) -> None:
    for col, share in df.isna().mean().items():
        if share > 0.0:
            logger.warning(f"Live data '{col}' NaN share: {share:.2%}")


def _extract_live_value(
    w: dict[str, Any], a: dict[str, Any], field: str, col: str
) -> Any:
    val = w.get("current", {}).get(field)
    if val is None:
        val = a.get("current", {}).get(field)
    if val is None:
        h = w.get("hourly", {}).get(field) or a.get("hourly", {}).get(field)
        if h and len(h) > 0:
            val = h[0]
    if val is None and col == "rain_mm":
        return 0.0
    return val


def _validate_live_columns(rec: dict[str, Any]) -> None:
    missing = [c for c in expected_columns("live") if c not in rec]
    if missing:
        raise DataValidationError(f"Missing live columns: {missing}")


def _build_live_record(
    w: dict, a: dict, lat: float, lon: float, name: str, tz: str = "UTC"
) -> dict[str, Any]:
    cw = w["current"]
    iso_time = datetime.fromtimestamp(cw["time"], ZoneInfo(tz)).isoformat()
    rec: dict[str, Any] = {
        "time": iso_time,
        "lat": lat,
        "lon": lon,
        "location": name,
    }
    for field, col in live_rename().items():
        rec[col] = _extract_live_value(w, a, field, col)
    _validate_live_columns(rec)
    return rec


def _live_params(
    lat: float, lon: float, tz: str, key: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    base = {**_common_params(lat, lon, tz, key), "timeformat": "unixtime"}
    w_curr = ",".join(live_fields("weather"))
    w_params = {
        **base,
        "current": w_curr,
        "hourly": "precipitation_probability",
        "forecast_hours": 1,
        "wind_speed_unit": "ms",
    }
    a_curr = ",".join(live_fields("air"))
    a_params = {**base, "current": a_curr}
    return w_params, a_params


def fetch_live(
    lat: float,
    lon: float,
    tz: str,
    api_base: str = "https://api.open-meteo.com/v1",
    aq_base: str = "https://air-quality-api.open-meteo.com/v1",
    key: str = "",
    out_path: Path | None = None,
    name: str | None = None,
) -> pd.DataFrame:
    logger.info(f"Fetching live data for ({lat}, {lon})")
    w_params, a_params = _live_params(lat, lon, tz, key)
    with ThreadPoolExecutor(max_workers=3) as ex:
        fw = ex.submit(_get, f"{api_base}/forecast", w_params)
        fa = ex.submit(_get, f"{aq_base}/air-quality", a_params)
        fn = ex.submit(lambda: name or _reverse_name(lat, lon))
        w_res, a_res, name = fw.result(), fa.result(), fn.result()
    _validate_live_payload(w_res, a_res)
    import pandas as pd

    df = pd.DataFrame([_build_live_record(w_res, a_res, lat, lon, name, tz=tz)])
    _warn_nan_share(df)
    logger.info(f"Live record fetched for {name} at {df['time'].iloc[0]}")
    if out_path:
        return append_live_csv(df, out_path)
    return df


def live(
    lat: float | None = None,
    lon: float | None = None,
    tz: str | None = None,
    cfg_path: Path | None = None,
    use_rich: bool = True,
) -> pd.DataFrame:
    cfg = load_config(cfg_path)
    u_lat = float(lat if lat is not None else cfg["location"]["lat"])
    u_lon = float(lon if lon is not None else cfg["location"]["lon"])
    u_tz = tz or cfg["location"]["tz"]
    eta = ETATracker(total_steps=2, use_rich=use_rich)
    try:
        with eta:
            with eta.step("Resolving location & live output path..."):
                name = resolve_location_name(cfg["location"], u_lat, u_lon)
                today = datetime.now(ZoneInfo(u_tz)).strftime("%Y-%m-%d")
                path = get_live_path(name, date_str=today)
            with eta.step("Fetching & appending live observation..."):
                purge_stale_location_files(path.parent, name)
                df = fetch_live(
                    u_lat,
                    u_lon,
                    u_tz,
                    api_base=cfg["api"]["forecast_base"],
                    aq_base=cfg["api"]["aq_base"],
                    key=get_api_key(),
                    out_path=path,
                    name=name,
                )
        logger.info(
            f"Live fetch completed in {eta.format_duration(eta.elapsed_seconds())}"
        )
        return df
    except Exception as exc:
        log_exception(logger, exc, context="Live fetch failed")
        raise
