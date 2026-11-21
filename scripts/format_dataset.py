from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
from data.core.config import PROJECT_ROOT, load_config
from data.storage.paths import _format_name, get_live_path, save_csv


def format_records(city: str, live_file: Path) -> None:
    if not live_file.exists():
        return
    df = pd.read_csv(live_file)
    if df.empty or "time" not in df.columns:
        return

    times = pd.to_datetime(df["time"], utc=True)
    df["dt"] = times

    df = df.sort_values("dt").reset_index(drop=True)
    now = datetime.now(timezone.utc)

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

    dates = df["dt"].dt.date.unique().tolist()

    for d in dates:
        day_mask = df["dt"].dt.date == d
        day_df = pd.DataFrame(df.loc[day_mask]).copy()

        if d < now.date() or len(day_df) >= 24:
            out_path = (
                PROJECT_ROOT
                / "dataset"
                / "raw"
                / f"{_format_name(city)}_hourly_{d}.csv"
            )
            if "raining" not in day_df.columns:
                day_df["raining"] = (day_df["rain_mm"].fillna(0.0) >= 0.1).astype(int)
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


def main() -> None:
    cfg = load_config()
    name = str(cfg["location"]["name"])
    path = get_live_path(name)
    format_records(name, path)


if __name__ == "__main__":
    main()
