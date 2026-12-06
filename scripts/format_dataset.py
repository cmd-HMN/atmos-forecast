import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from data.core.config import PROJECT_ROOT, load_config
from data.storage.paths import _format_name, save_csv


def _parse_tz_time(val: str, tz: ZoneInfo) -> datetime:
    dt = datetime.fromisoformat(str(val))
    if dt.tzinfo is None:
        return dt.replace(tzinfo=tz)
    return dt.astimezone(tz)


def format_records(city: str, live_file: Path, tz_name: str = "UTC") -> None:
    if not live_file.exists():
        return

    df = pd.read_csv(live_file)
    if df.empty or "time" not in df.columns:
        return

    tz = ZoneInfo(tz_name)
    df["dt"] = df["time"].map(lambda v: _parse_tz_time(v, tz))
    df = df.sort_values("dt").reset_index(drop=True)
    now = datetime.now(tz)

    hist_cols = [
        "time",
        "temp",
        "humidity",
        "pressure",
        "wind_speed",
        "wind_deg",
        "rain_mm",
        "cloud_cover",
        "dew_point",
        "feels_like",
        "surface_pressure",
        "shortwave_rad",
        "direct_rad",
        "diffuse_rad",
        "wind_gust",
        "weather_code",
        "is_day",
        "uv_index",
        "aqi",
        "pm25",
        "pm10",
        "uv_clear_sky",
        "no2",
        "co",
        "so2",
        "o3",
        "dust",
        "aod",
        "location",
        "lat",
        "lon",
        "raining",
    ]
    dates = df["dt"].map(lambda x: x.date()).unique().tolist()
    slug = _format_name(city)
    to_drop_dates = []
    prev_script = PROJECT_ROOT / "scripts" / "prev_day.sh"

    for d in dates:
        if d < now.date():
            day_mask = df["dt"].map(lambda x: x.date()) == d
            day_df = pd.DataFrame(df.loc[day_mask]).copy()

            if len(day_df) >= 24:
                out_path = PROJECT_ROOT / "dataset" / "raw" / f"{slug}_hourly_{d}.csv"
                day_df["time"] = day_df["dt"].map(lambda x: x.isoformat())
                if "raining" not in day_df.columns:
                    day_df["raining"] = (day_df["rain_mm"].fillna(0.0) >= 0.1).astype(
                        int
                    )
                keep_cols = [c for c in hist_cols if c in day_df.columns]
                for c in day_df.columns:
                    if c not in keep_cols and c not in ("dt", "rain_prob"):
                        keep_cols.append(c)
                sub_df = pd.DataFrame(day_df[keep_cols])
                if out_path.exists():
                    old_df = pd.read_csv(out_path)
                    combined = pd.concat([old_df, sub_df], ignore_index=True)
                    deduped = combined.loc[~combined["time"].duplicated(keep="last")]
                    save_csv(pd.DataFrame(deduped), out_path)
                else:
                    save_csv(sub_df, out_path)
                to_drop_dates.append(d)

            else:
                res = subprocess.run(["bash", str(prev_script), str(d)], check=False)
                if res.returncode == 0:
                    to_drop_dates.append(d)

    if to_drop_dates:
        keep_mask = ~df["dt"].map(lambda x: x.date()).isin(to_drop_dates)
        remaining = df.loc[keep_mask].drop(columns=["dt"])
        if remaining.empty:
            live_file.unlink(missing_ok=True)
        else:
            remaining.to_csv(live_file, index=False)


def _iter_live_files(city: str, live_dir: Path | None = None) -> list[Path]:
    folder = live_dir or (PROJECT_ROOT / "dataset" / "live")
    if not folder.exists():
        return []
    slug = _format_name(city)
    files = sorted(folder.glob(f"{slug}_hourly_live_*.csv"))
    legacy = folder / f"{slug}_live.csv"
    if legacy.exists():
        files.append(legacy)
    return files


def main() -> None:
    cfg = load_config()
    name = str(cfg["location"]["name"])
    tz_name = str(cfg["location"]["tz"])
    for path in _iter_live_files(name):
        format_records(name, path, tz_name=tz_name)


if __name__ == "__main__":
    main()
