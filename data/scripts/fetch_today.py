import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from data.core.config import get_api_key, load_config
from data.core.http import _reverse_name
from data.core.log import console, setup_logging
from data.fetchers.history import fetch_history
from data.storage.paths import append_today_csv, get_today_path

logger = logging.getLogger(__name__)


def _get_window(hours: int = 24) -> tuple[str, str]:
    now = datetime.now(timezone.utc)
    start_dt = now - timedelta(hours=hours)
    return start_dt.strftime("%Y-%m-%d"), now.strftime("%Y-%m-%d")


def fetch_today_history(
    lat: float,
    lon: float,
    tz: str,
    api_base: str = "https://archive-api.open-meteo.com/v1",
    aq_base: str = "https://air-quality-api.open-meteo.com/v1",
    key: str = "",
    hours: int = 24,
    out_path: Path | None = None,
) -> pd.DataFrame:
    start_date, end_date = _get_window(hours)
    df = fetch_history(
        lat,
        lon,
        tz,
        start_date,
        end_date,
        api_base=api_base,
        aq_base=aq_base,
        key=key,
    )
    df_sorted = df.sort_values(by="time") if "time" in df.columns else df
    latest_df = df_sorted.tail(hours)
    if out_path:
        return append_today_csv(latest_df, out_path)
    return latest_df


def run_today(
    lat: float | None = None,
    lon: float | None = None,
    tz: str | None = None,
    hours: int = 24,
    cfg_path: Path | None = None,
) -> pd.DataFrame:
    cfg = load_config(cfg_path)
    u_lat = float(lat if lat is not None else cfg["location"]["lat"])
    u_lon = float(lon if lon is not None else cfg["location"]["lon"])
    u_tz = tz or cfg["location"]["tz"]
    with console.status(f"[bold green]Fetching last {hours}h historical data..."):
        name = _reverse_name(u_lat, u_lon)
        path = get_today_path(name)
        return fetch_today_history(
            u_lat,
            u_lon,
            u_tz,
            api_base=cfg["api"]["archive_base"],
            aq_base=cfg["api"]["aq_base"],
            key=get_api_key(),
            hours=hours,
            out_path=path,
        )


if __name__ == "__main__":
    setup_logging()
    run_today()
