from pathlib import Path
from typing import Any

import polars as pl

from common.config import PROJECT_ROOT
from common.exceptions import DataMissingError
from data.storage.hopsworks import pull_dataset


def resolve_raw_dir(
    raw_dir: Path | None = None, cfg: dict[str, Any] | None = None
) -> Path:
    if raw_dir is not None:
        path = raw_dir.resolve()
    elif cfg and "paths" in cfg and cfg["paths"].get("raw_dir"):
        path = (PROJECT_ROOT / str(cfg["paths"]["raw_dir"])).resolve()
    else:
        path = PROJECT_ROOT / "dataset" / "raw"
    if not path.is_dir() or not any(path.glob("*.csv")):
        try:
            pull_dataset(subdirs=["raw"], local_dir=path.parent)
        except Exception as exc:
            raise DataMissingError(
                f"No raw CSV files found in {path} and Hopsworks pull failed: {exc}"
            ) from exc
    if not path.is_dir() or not any(path.glob("*.csv")):
        raise DataMissingError(f"No CSV files found in raw directory: {path}")
    return path


def normalize_time(
    df: pl.DataFrame, time_col: str = "time", tz: str = "Asia/Karachi"
) -> pl.DataFrame:
    if time_col not in df.columns:
        raise DataMissingError(f"Missing required timestamp column '{time_col}'")
    dtype = df.schema[time_col]
    if dtype == pl.String:
        return df.with_columns(
            pl.col(time_col).str.to_datetime(time_zone=tz).dt.replace_time_zone(None)
        )
    if getattr(dtype, "time_zone", None) is not None:
        return df.with_columns(
            pl.col(time_col).dt.convert_time_zone(tz).dt.replace_time_zone(None)
        )
    return df


def load_raw_dataset(
    raw_dir: Path | None = None,
    time_col: str = "time",
    tz: str | None = None,
    cfg: dict[str, Any] | None = None,
) -> pl.DataFrame:
    resolved_tz = (
        tz
        or (cfg.get("time", {}).get("source_tz") if cfg else None)
        or (cfg.get("location", {}).get("tz") if cfg else None)
        or "Asia/Karachi"
    )
    path = resolve_raw_dir(raw_dir, cfg=cfg)
    files = sorted(path.glob("*.csv"))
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
        raise DataMissingError(f"All CSV files in {path} are empty")
    return (
        pl.concat(frames, how="diagonal_relaxed")
        .pipe(normalize_time, time_col=time_col, tz=str(resolved_tz))
        .sort(time_col)
        .unique(subset=[time_col], keep="last", maintain_order=True)
    )


def get_missing_cols(df: pl.DataFrame) -> dict[str, int]:
    counts: dict[str, int] = {}
    for col, dtype in df.schema.items():
        expr = pl.col(col).fill_nan(None) if dtype.is_float() else pl.col(col)
        n_null = int(df.select(expr.null_count()).item())
        if n_null > 0:
            counts[col] = n_null
    return counts


def fill_nans(
    df: pl.DataFrame, limit: int | None = 3, time_col: str = "time"
) -> pl.DataFrame:
    ordered = df.sort(time_col) if time_col in df.columns else df
    exprs: list[pl.Expr] = []
    for col, dtype in ordered.schema.items():
        if col == time_col:
            continue
        expr = pl.col(col).fill_nan(None) if dtype.is_float() else pl.col(col)
        exprs.append(expr.forward_fill(limit=limit).alias(col))
    return ordered.with_columns(exprs) if exprs else ordered


def find_time_gaps(df: pl.DataFrame, time_col: str = "time") -> pl.DataFrame:
    ordered = df.sort(time_col)
    return (
        ordered.with_columns(
            prev_time=pl.col(time_col).shift(1),
            missing_hours=(
                pl.col(time_col) - pl.col(time_col).shift(1)
            ).dt.total_hours()
            - 1,
        )
        .filter(pl.col("missing_hours") > 0)
        .select(
            fetch_start=pl.col("prev_time") + pl.duration(hours=1),
            fetch_end=pl.col(time_col) - pl.duration(hours=1),
            missing_hours=pl.col("missing_hours"),
        )
    )
