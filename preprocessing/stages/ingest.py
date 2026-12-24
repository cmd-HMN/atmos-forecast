import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from common.exceptions import (
    DataMissingError,
    ParityError,
    PipelineError,
    SchemaMismatchError,
)
from data.storage.hopsworks import pull_dataset
from data.storage.paths import _format_name

REQUIRED_INPUT_COLS: list[str] = [
    "time",
    "temp",
    "humidity",
    "pressure",
    "wind_speed",
    "wind_deg",
    "rain_mm",
    "cloud_cover",
    "dew_point",
    "shortwave_rad",
    "wind_gust",
    "uv_index",
    "aqi",
    "pm25",
    "pm10",
    "no2",
    "co",
    "so2",
    "o3",
    "dust",
    "aod",
    "raining",
]

DROP_REASONS: dict[str, str] = {
    "location": "Constant single-city metadata",
    "lat": "Constant latitude metadata",
    "lon": "Constant longitude metadata",
    "surface_pressure": "Near-duplicate of pressure",
    "feels_like": "Formula clone of temp and humidity",
    "uv_clear_sky": "Near-duplicate of uv_index",
    "direct_rad": "Redundant component of shortwave_rad",
    "diffuse_rad": "Redundant component of shortwave_rad",
    "weather_code": "Redundant categorical encoding",
    "is_day": "Redundant with cyclical hour",
    "rain_prob": "Live-only forecast probability",
    "time_local": "Redundant local timestamp string",
}


def fetch_latest_live(root: Path) -> None:
    proc = subprocess.run(
        ["uv", "run", "python", "-m", "data", "live"],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise PipelineError(
            f"Live fetch failed (exit {proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
        )


def read_csv_dir(directory: Path, location: str | None = None) -> pl.DataFrame:
    prefix = f"{_format_name(location)}_" if location else ""
    if not directory.is_dir() or not any(directory.glob("*.csv")):
        try:
            pull_dataset(subdirs=[directory.name], local_dir=directory.parent)
        except Exception as exc:
            raise DataMissingError(
                f"No CSV files in {directory} and Hopsworks pull failed: {exc}"
            ) from exc
    files = sorted(directory.glob(f"{prefix}*.csv" if prefix else "*.csv"))
    if not files:
        raise DataMissingError(f"No CSV files found in {directory}")
    frames: list[pl.DataFrame] = []
    for f in files:
        if f.stat().st_size == 0:
            continue
        try:
            frame = pl.read_csv(f)
        except pl.exceptions.NoDataError:
            continue
        if frame.height > 0:
            frames.append(frame)
    if not frames:
        raise DataMissingError(f"All CSV files in {directory} are empty")
    return pl.concat(frames, how="diagonal_relaxed")


def inspect_units(df: pl.DataFrame) -> dict[str, str]:
    units: dict[str, str] = {}
    if "wind_speed" in df.columns:
        units["wind_speed"] = (
            "m/s"
            if float(np.max(df["wind_speed"].drop_nulls().to_numpy())) <= 60.0
            else "km/h"
        )
    if "wind_gust" in df.columns:
        units["wind_gust"] = (
            "m/s"
            if float(np.max(df["wind_gust"].drop_nulls().to_numpy())) <= 100.0
            else "km/h"
        )
    if "pressure" in df.columns:
        units["pressure"] = (
            "hPa"
            if 850.0
            <= float(np.median(df["pressure"].drop_nulls().to_numpy()))
            <= 1100.0
            else "unknown"
        )
    if "rain_mm" in df.columns:
        units["rain_mm"] = (
            "mm"
            if 0.0 <= float(np.max(df["rain_mm"].drop_nulls().to_numpy())) <= 500.0
            else "unknown"
        )
    return units


def snap_to_hour(
    df: pl.DataFrame, time_col: str = "time"
) -> tuple[pl.DataFrame, dict[str, int], list[datetime]]:
    if time_col not in df.columns:
        raise SchemaMismatchError(f"Missing required timestamp column '{time_col}'")
    dtype = df.schema[time_col]
    if dtype == pl.String:
        parsed = df.with_columns(pl.col(time_col).str.to_datetime(time_zone="UTC"))
    elif getattr(dtype, "time_zone", None) is not None:
        parsed = df.with_columns(pl.col(time_col).dt.convert_time_zone("UTC"))
    else:
        parsed = df.with_columns(pl.col(time_col).dt.replace_time_zone("UTC"))

    parsed = parsed.sort(time_col)
    is_sub = (pl.col(time_col).dt.minute() != 0) | (pl.col(time_col).dt.second() != 0)
    sub_hourly = parsed.filter(is_sub)
    snapped_hours = (
        sub_hourly.select(pl.col(time_col).dt.truncate("1h").alias(time_col))
        .unique()
        .sort(time_col)[time_col]
        .to_list()
    )
    ranked = parsed.with_columns(
        pl.col(time_col).dt.truncate("1h").alias("_hour"),
        is_sub.cast(pl.Int8).alias("_is_sub"),
    ).sort(["_hour", "_is_sub", time_col])
    deduped = (
        ranked.unique(subset=["_hour"], keep="first", maintain_order=True)
        .with_columns(pl.col("_hour").alias(time_col))
        .drop(["_hour", "_is_sub"])
        .sort(time_col)
    )
    stats = {
        "rows_in": df.height,
        "sub_hourly_snapped": sub_hourly.height,
        "duplicates_removed": df.height - deduped.height,
        "rows_out": deduped.height,
    }
    return deduped, stats, snapped_hours


def derive_raining(df: pl.DataFrame, threshold: float = 0.1) -> pl.DataFrame:
    if "rain_mm" not in df.columns:
        raise SchemaMismatchError(
            "Missing required column 'rain_mm' to derive 'raining'"
        )
    return df.with_columns(
        (pl.col("rain_mm").cast(pl.Float64) >= threshold).cast(pl.Int8).alias("raining")
    )


def align_numeric_schema(df: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    exprs: list[pl.Expr] = [pl.col("time")]
    for col in cols:
        if col == "time":
            continue
        if col in {"raining", "is_day", "weather_code"}:
            exprs.append(pl.col(col).cast(pl.Int64))
        else:
            exprs.append(pl.col(col).cast(pl.Float64))
    return df.select(exprs)


def schema_diff(
    raw: pl.DataFrame,
    live: pl.DataFrame,
    required_cols: list[str],
    required_units: dict[str, str],
) -> dict[str, Any]:
    raw_cols, live_cols = set(raw.columns), set(live.columns)
    missing_req_raw = sorted(set(required_cols) - raw_cols)
    missing_req_live = sorted(set(required_cols) - live_cols)
    if missing_req_raw:
        raise SchemaMismatchError(
            f"Archive missing required columns: {missing_req_raw}"
        )
    if missing_req_live:
        raise SchemaMismatchError(
            f"Live data missing required columns: {missing_req_live}"
        )

    shared = sorted(raw_cols & live_cols)
    dtype_mismatches = {
        c: {"raw": str(raw.schema[c]), "live": str(live.schema[c])}
        for c in shared
        if raw.schema[c] != live.schema[c]
    }
    raw_u, live_u = inspect_units(raw), inspect_units(live)
    unit_mismatches = {
        c: {"expected": u, "raw": raw_u.get(c), "live": live_u.get(c)}
        for c, u in required_units.items()
        if raw_u.get(c) != u or live_u.get(c) != u
    }
    return {
        "missing_in_live": sorted(raw_cols - live_cols),
        "missing_in_raw": sorted(live_cols - raw_cols),
        "dtype_mismatches": dtype_mismatches,
        "unit_mismatches": unit_mismatches,
    }


def overlap_report(
    raw: pl.DataFrame, live: pl.DataFrame, thresholds: dict[str, float]
) -> dict[str, Any]:
    shared_num = [
        c
        for c in raw.columns
        if c in live.columns and c != "time" and raw.schema[c].is_numeric()
    ]
    joined = raw.select(["time", *shared_num]).join(
        live.select(["time", *shared_num]), on="time", how="inner", suffix="_live"
    )
    metrics: dict[str, dict[str, Any]] = {}
    flagged: list[str] = []
    default_thr = float(thresholds.get("default", 5.0))
    for col in shared_num:
        thr = float(thresholds.get(col, default_thr))
        if joined.height == 0:
            metrics[col] = {
                "mae": None,
                "corr": None,
                "threshold": thr,
                "flagged": False,
            }
            continue
        a = joined[col].cast(pl.Float64).to_numpy()
        b = joined[f"{col}_live"].cast(pl.Float64).to_numpy()
        mae = float(np.nanmean(np.abs(a - b)))
        corr = (
            float(np.corrcoef(a, b)[0, 1])
            if np.nanstd(a) > 0 and np.nanstd(b) > 0
            else None
        )
        is_flag = mae > thr
        if is_flag:
            flagged.append(col)
        metrics[col] = {
            "mae": round(mae, 4),
            "corr": round(corr, 4) if corr is not None else None,
            "threshold": thr,
            "flagged": is_flag,
        }
    return {
        "overlap_hours": joined.height,
        "flagged_columns": flagged,
        "metrics": metrics,
    }


def _bridge_short_gaps(
    df: pl.DataFrame, max_gap_hours: int = 24, time_col: str = "time"
) -> pl.DataFrame:
    if df.height < 2:
        return df
    ordered = df.sort(time_col)
    steps = (
        ordered.select(
            (pl.col(time_col) - pl.col(time_col).shift(1))
            .dt.total_hours()
            .alias("step_h")
        )
        .filter(pl.col("step_h").is_not_null() & (pl.col("step_h") != 1))
    )
    if steps.height == 0:
        return ordered
    max_step = int(steps["step_h"].max())
    if max_step > max_gap_hours:
        return ordered
    min_t = ordered[time_col].min()
    max_t = ordered[time_col].max()
    grid = pl.DataFrame(
        {
            time_col: pl.datetime_range(
                min_t, max_t, interval="1h", eager=True, time_zone="UTC"
            )
        }
    )
    value_cols = [c for c in ordered.columns if c != time_col]
    return grid.join(ordered, on=time_col, how="left").with_columns(
        [pl.col(c).forward_fill() for c in value_cols]
    )


def assert_hourly_continuity(
    df: pl.DataFrame, label: str, time_col: str = "time"
) -> None:
    ordered = df.sort(time_col)
    diffs = ordered.with_columns(
        prev_time=pl.col(time_col).shift(1),
        step_h=(pl.col(time_col) - pl.col(time_col).shift(1)).dt.total_hours(),
    ).filter(pl.col("step_h").is_not_null() & (pl.col("step_h") != 1))
    if diffs.height > 0:
        first = diffs.row(0, named=True)
        start_gap = first["prev_time"].strftime("%Y-%m-%d")
        end_gap = first[time_col].strftime("%Y-%m-%d")
        raise ParityError(
            f"{label} is not strictly hourly ({diffs.height} gap(s), first between {first['prev_time']} and {first[time_col]}). "
            f"Backfill with: uv run atmos data history --start {start_gap} --end {end_gap}"
        )


def assert_parity(
    raw: pl.DataFrame, live: pl.DataFrame, required_units: dict[str, str]
) -> None:
    # Live is an append-only observation log that may contain old sparse rows
    # from before the archive cutoff. Only the archive and the merged frame
    # need strict hourly continuity; live parity checks schema/dtypes/units.
    assert_hourly_continuity(raw, "Archive frame")
    if raw.columns != live.columns:
        raise ParityError(
            f"Column order mismatch between archive and live: {raw.columns} vs {live.columns}"
        )
    bad_dtypes = {
        c: (str(raw.schema[c]), str(live.schema[c]))
        for c in raw.columns
        if raw.schema[c] != live.schema[c]
    }
    if bad_dtypes:
        raise ParityError(f"Dtype mismatches after alignment: {bad_dtypes}")
    raw_u, live_u = inspect_units(raw), inspect_units(live)
    bad_units = {
        c: (raw_u.get(c), live_u.get(c), u)
        for c, u in required_units.items()
        if raw_u.get(c) != u or live_u.get(c) != u
    }
    if bad_units:
        raise ParityError(f"Unit mismatches after alignment: {bad_units}")


def apply_physical_bounds(
    df: pl.DataFrame, bounds: dict[str, Any]
) -> tuple[pl.DataFrame, dict[str, int]]:
    counts: dict[str, int] = {}
    out = df
    range_cols = [
        "temp",
        "humidity",
        "pressure",
        "wind_speed",
        "wind_gust",
        "wind_deg",
        "rain_mm",
        "cloud_cover",
        "uv_index",
        "aqi",
        "shortwave_rad",
    ]
    exprs: list[pl.Expr] = []
    for col in range_cols:
        if col not in out.columns or col not in bounds:
            continue
        lo, hi = bounds[col]
        n_bad = out.filter((pl.col(col) < lo) | (pl.col(col) > hi)).height
        if n_bad > 0:
            counts[f"{col}_clipped"] = n_bad
        exprs.append(pl.col(col).clip(lo, hi).alias(col))
    min_conc = float(bounds["min_concentration"])
    for col in ["pm25", "pm10", "no2", "co", "so2", "o3", "dust", "aod"]:
        if col not in out.columns:
            continue
        n_bad = out.filter(pl.col(col) < min_conc).height
        if n_bad > 0:
            counts[f"{col}_clipped_min"] = n_bad
        exprs.append(pl.col(col).clip(lower_bound=min_conc).alias(col))
    out = out.with_columns(exprs)

    if {"is_day", "uv_index"} <= set(out.columns):
        n_uv = out.filter((pl.col("is_day") == 0) & (pl.col("uv_index") > 0)).height
        if n_uv > 0:
            counts["uv_zeroed_at_night"] = n_uv
        out = out.with_columns(
            pl.when(pl.col("is_day") == 0)
            .then(0.0)
            .otherwise(pl.col("uv_index"))
            .alias("uv_index")
        )
    if {"wind_gust", "wind_speed"} <= set(out.columns):
        n_wg = out.filter(pl.col("wind_gust") < pl.col("wind_speed")).height
        if n_wg > 0:
            counts["wind_gust_raised_to_speed"] = n_wg
        out = out.with_columns(
            pl.max_horizontal("wind_gust", "wind_speed").alias("wind_gust")
        )
    if {"dew_point", "temp"} <= set(out.columns):
        tol = float(bounds["dew_point_tol"])
        n_dp = out.filter(pl.col("dew_point") > pl.col("temp") + tol).height
        if n_dp > 0:
            counts["dew_point_clipped_to_temp"] = n_dp
        out = out.with_columns(
            pl.min_horizontal("dew_point", pl.col("temp") + tol).alias("dew_point")
        )
    return derive_raining(out, float(bounds["rain_threshold_mm"])), counts


def causal_ffill_and_drop(
    df: pl.DataFrame, limit: int = 3
) -> tuple[pl.DataFrame, list[datetime], dict[str, int]]:
    value_cols = [c for c in df.columns if c != "time"]
    ordered = df.sort("time").with_columns(
        pl.any_horizontal([pl.col(c).is_null() for c in value_cols]).alias("_had_null")
    )
    filled = ordered.with_columns(
        [pl.col(c).forward_fill(limit=limit) for c in value_cols]
    )
    still_null = pl.any_horizontal([pl.col(c).is_null() for c in value_cols])
    gap_times = filled.filter(pl.col("_had_null") & ~still_null)["time"].to_list()
    dropped = int(filled.filter(still_null).height)
    clean = filled.filter(~still_null).drop("_had_null")
    return (
        clean,
        gap_times,
        {
            "rows_gap_filled": len(gap_times),
            "rows_dropped_long_gap": dropped,
            "rows_after": clean.height,
        },
    )


def run_p1(
    root: Path, cfg: dict[str, Any], fetch_live_flag: bool = False
) -> dict[str, Any]:
    if fetch_live_flag:
        fetch_latest_live(root)
    raw_dir = root / cfg["paths"]["raw_dir"]
    live_dir = root / cfg["paths"]["live_dir"]
    proc_dir = root / cfg["paths"]["processed_dir"]
    proc_dir.mkdir(parents=True, exist_ok=True)

    location = str(cfg["location"]["name"])
    raw_snapped, raw_stats, raw_snapped_h = snap_to_hour(
        read_csv_dir(raw_dir, location)
    )
    live_snapped, live_stats, live_snapped_h = snap_to_hour(
        read_csv_dir(live_dir, location)
    )
    live_only = set(cfg["parity"]["live_only_cols"])
    live_snapped = live_snapped.drop(
        [c for c in live_only if c in live_snapped.columns]
    )

    thr = float(cfg["bounds"]["rain_threshold_mm"])
    raw_snapped = derive_raining(raw_snapped, thr)
    live_snapped = derive_raining(live_snapped, thr)

    order = [
        c
        for c in raw_snapped.columns
        if c not in live_only and c in live_snapped.columns
    ]
    raw_aligned = align_numeric_schema(raw_snapped, order)
    live_aligned = align_numeric_schema(live_snapped, order)

    diff = schema_diff(
        raw_aligned, live_aligned, REQUIRED_INPUT_COLS, cfg["parity"]["required_units"]
    )
    overlap = overlap_report(
        raw_aligned, live_aligned, cfg["parity"]["overlap_mae_thresholds"]
    )
    live_aligned = _bridge_short_gaps(live_aligned, max_gap_hours=24)
    assert_parity(raw_aligned, live_aligned, cfg["parity"]["required_units"])

    last_raw = raw_aligned["time"].max()
    merged = pl.concat(
        [raw_aligned, live_aligned.filter(pl.col("time") > last_raw)], how="vertical"
    ).sort("time")
    merged = _bridge_short_gaps(merged, max_gap_hours=24)
    assert_hourly_continuity(merged, "Merged history+live frame")

    bounded, bound_fixes = apply_physical_bounds(merged, cfg["bounds"])
    clean_pre, gap_times, ffill_stats = causal_ffill_and_drop(
        bounded, limit=int(cfg["time"]["ffill_limit_hours"])
    )
    clean = clean_pre.drop(
        [c for c in cfg["parity"]["drop_cols"] if c in clean_pre.columns]
    )
    assert_hourly_continuity(clean, "Clean hourly export")
    clean.write_parquet(proc_dir / "clean_hourly.parquet")

    parity = {
        "archive_range_utc": [
            str(raw_aligned["time"].min()),
            str(raw_aligned["time"].max()),
        ],
        "live_range_utc": [
            str(live_aligned["time"].min()),
            str(live_aligned["time"].max()),
        ],
        "raw_snap_stats": raw_stats,
        "live_snap_stats": live_stats,
        "schema_diff": diff,
        "overlap_report": overlap,
    }
    (proc_dir / "parity_report.json").write_text(
        json.dumps(parity, indent=2), encoding="utf-8"
    )

    manifest = {
        "created_by": "preprocessing.stages.ingest",
        "rows": clean.height,
        "time_range_utc": [str(clean["time"].min()), str(clean["time"].max())],
        "archive_end_utc": str(last_raw),
        "bound_fixes": bound_fixes,
        "ffill_stats": ffill_stats,
        "dropped_reasons": DROP_REASONS,
    }
    (proc_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return {
        "clean": clean,
        "raw_aligned": raw_aligned,
        "live_aligned": live_aligned,
        "archive_end": last_raw,
        "gap_times": gap_times,
        "snapped_times": sorted(set(raw_snapped_h) | set(live_snapped_h)),
        "parity": parity,
        "bound_fixes": bound_fixes,
        "ffill_stats": ffill_stats,
    }
