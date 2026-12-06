from __future__ import annotations

from pathlib import Path

import polars as pl

from data.storage.hopsworks import pull_dataset

MIN_SPEED: float = 0.0
MAX_SPEED: float = 120.0
RAIN_THRESHOLD: float = 0.1
MIN_RAIN_MM: float = 0.0
MAX_RAIN_MM: float = 500.0

MIN_TEMP: float = -90.0
MAX_TEMP: float = 60.0
DEW_POINT_TOL: float = 0.5

MIN_HUMIDITY: float = 0.0
MAX_HUMIDITY: float = 100.0
MIN_CLOUD_COVER: float = 0.0
MAX_CLOUD_COVER: float = 100.0

MIN_WIND_DEG: float = 0.0
MAX_WIND_DEG: float = 360.0

MIN_PRESSURE: float = 950.0
MAX_PRESSURE: float = 1050.0

MIN_UV: float = 0.0
MAX_UV: float = 15.0
NIGHT_UV_TARGET: float = 0.0

MIN_AQI: float = 0.0
MAX_AQI: float = 500.0
MIN_CONCENTRATION: float = 0.0
MIN_RADIATION: float = 0.0

RAD: list[str] = ["shortwave_rad", "direct_rad", "diffuse_rad"]
CONC: list[str] = ["pm25", "pm10", "no2", "co", "so2", "o3", "dust", "aod"]
CONST_COLS: list[str] = ["location", "lat", "lon"]
STRING: list[str] = ["time"]
INT: list[str] = ["wind_deg", "weather_code", "is_day", "aqi", "raining"]
FLOAT: list[str] = [
    "temp",
    "humidity",
    "pressure",
    "wind_speed",
    "rain_mm",
    "cloud_cover",
    "dew_point",
    "feels_like",
    "surface_pressure",
    "shortwave_rad",
    "direct_rad",
    "diffuse_rad",
    "wind_gust",
    "uv_index",
    "pm25",
    "pm10",
    "uv_clear_sky",
    "no2",
    "co",
    "so2",
    "o3",
    "dust",
    "aod",
]
NUM: list[str] = INT + FLOAT
CAT: list[str] = ["location", "weather_code", "is_day", "raining"]

SKEWED: list[str] = [
    "rain_mm",
    "dust",
    "co",
    "pm10",
    "so2",
    "pm25",
    "no2",
    "aod",
    "wind_speed",
    "wind_gust",
]
YSKEWED: list[str] = [
    "dust",
    "co",
    "pm10",
    "so2",
    "pm25",
    "no2",
    "aod",
    "wind_speed",
    "wind_gust",
]
SUFFIX: dict[str, str] = {"yeojohnson": "_yj", "log1p": "_log", "sqrt": "_sqrt"}

TARGETS: list[str] = [
    "aqi",
    "temp",
    "rain_mm",
    "raining",
    "humidity",
    "uv_index",
    "wind_speed",
    "wind_deg",
]
AQ_COLS: list[str] = ["aqi", "pm25", "pm10", "no2", "co", "so2", "o3", "dust", "aod"]
WEATHER_COLS: list[str] = [
    "temp",
    "humidity",
    "pressure",
    "wind_speed",
    "shortwave_rad",
]
SMOG_COLS: list[str] = ["aqi", "pm25", "pm10", "co", "no2", "aod", "wind_speed"]

KP_COLS: list[str] = [
    "wind_deg",
    "is_day",
    "aqi",
    "raining",
    "temp",
    "humidity",
    "pressure",
    "wind_speed",
    "rain_mm",
    "cloud_cover",
    "shortwave_rad",
    "uv_index",
    "pm25",
    "no2",
    "co",
    "so2",
    "o3",
    "dust",
    "aod",
]

# --- Plot & display constants ---
YEAR_COLORS: list[str] = ["#1b3b5c", "#d95f02", "#1b9e77", "#7570b3", "#e7298a"]
WEEKDAY_LABELS: list[str] = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MONTH_LABELS: list[str] = [
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
]
SEASONS: list[str] = ["Winter (DJF)", "Spring (MAM)", "Summer (JJA)", "Autumn (SON)"]
QUANTILES: list[float] = [0.01, 0.05, 0.50, 0.95, 0.99]


def find_raw_dir() -> Path:
    """Walk upward from cwd to locate dataset/raw, pulling from Hopsworks if absent."""
    for parent in [Path.cwd(), *Path.cwd().parents]:
        candidate = parent / "dataset" / "raw"
        if candidate.is_dir() and any(candidate.glob("*.csv")):
            return candidate
        if (parent / "pyproject.toml").is_file():
            pull_dataset(subdirs=["raw"], local_dir=parent / "dataset")
            if candidate.is_dir() and any(candidate.glob("*.csv")):
                return candidate
    raise FileNotFoundError(f"Could not find 'dataset/raw' above {Path.cwd()}")


def normalize_time(
    df: pl.DataFrame,
    time_col: str = "time",
    tz: str = "Asia/Karachi",
) -> pl.DataFrame:
    """Convert time_col to naive local Datetime in tz."""
    dtype = df.schema[time_col]
    if dtype == pl.String:
        expr = pl.col(time_col).str.to_datetime(time_zone=tz).dt.replace_time_zone(None)
        return df.with_columns(expr)
    if getattr(dtype, "time_zone", None) is not None:
        expr = pl.col(time_col).dt.convert_time_zone(tz).dt.replace_time_zone(None)
        return df.with_columns(expr)
    return df


def load_raw_dataset(
    raw_dir: str | Path | None = None,
    time_col: str = "time",
    tz: str = "Asia/Karachi",
) -> pl.DataFrame:
    """Load, merge, normalize, sort, and deduplicate all raw hourly CSVs."""
    path = Path(raw_dir).resolve() if raw_dir else find_raw_dir()
    files = sorted(path.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found in: {path} (cwd={Path.cwd()})")

    return (
        pl.concat([pl.read_csv(f) for f in files], how="diagonal_relaxed")
        .pipe(normalize_time, time_col=time_col, tz=tz)
        .sort(time_col)
        .unique(subset=[time_col], keep="last", maintain_order=True)
    )


def find_time_gaps(df: pl.DataFrame, time_col: str = "time") -> pl.DataFrame:
    """Return intervals where consecutive timestamps differ by more than 1 hour."""
    sub = normalize_time(df, time_col=time_col).sort(time_col)
    return (
        sub.with_columns(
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


_normalize_time = normalize_time


def get_missing_cols(
    df: pl.DataFrame,
    treat_empty_str_as_missing: bool = True,
    extra_missing_strings: tuple[str, ...] = ("NA", "N/A", "null", "NaN"),
) -> list[str]:
    """Return columns with missing values across any dtype (int, float, string, etc.)."""
    exprs: list[pl.Expr] = []
    extra_lower = {s.lower() for s in extra_missing_strings}

    for name, dtype in df.schema.items():
        expr = pl.col(name)
        if dtype.is_float():
            expr = expr.fill_nan(None)
        elif dtype == pl.String and (
            treat_empty_str_as_missing or extra_missing_strings
        ):
            if treat_empty_str_as_missing and extra_missing_strings:
                is_blank = expr.str.strip_chars().str.len_chars() == 0
                is_sentinel = (
                    expr.str.strip_chars().str.to_lowercase().is_in(extra_lower)
                )
                expr = pl.when(is_blank | is_sentinel).then(None).otherwise(expr)
            elif treat_empty_str_as_missing:
                expr = (
                    pl.when(expr.str.strip_chars().str.len_chars() == 0)
                    .then(None)
                    .otherwise(expr)
                )
            else:
                is_sentinel = (
                    expr.str.strip_chars().str.to_lowercase().is_in(extra_lower)
                )
                expr = pl.when(is_sentinel).then(None).otherwise(expr)
        exprs.append(expr.null_count().alias(name))

    counts = df.select(exprs).row(0, named=True)
    return [col for col, cnt in counts.items() if cnt > 0]


def _missing_mask(data: pl.DataFrame, col: str) -> pl.Expr:
    expr = pl.col(col)
    if data.schema[col].is_float():
        expr = expr.fill_nan(None)
    return expr.is_null()


def _drop_rows_if_missing(
    data: pl.DataFrame,
    drop_if_missing_cols: list[str] | None,
) -> pl.DataFrame:
    if not drop_if_missing_cols:
        return data
    valid_cols = [c for c in drop_if_missing_cols if c in data.columns]
    if not valid_cols:
        return data
    has_missing = pl.any_horizontal([_missing_mask(data, c) for c in valid_cols])
    return data.filter(~has_missing)


def _forward_fill_col(
    data: pl.DataFrame,
    col: str,
    limit: int | None = None,
    bfill_leading: bool = True,
) -> pl.Expr:
    expr = pl.col(col)
    if data.schema[col].is_float():
        expr = expr.fill_nan(None)
    expr = expr.forward_fill(limit=limit)
    if bfill_leading:
        expr = expr.backward_fill(limit=limit)
    return expr.alias(col)


def fill_nans(
    bdata: pl.DataFrame,
    target_cols: list[str] | None = None,
    drop_if_missing_cols: list[str] | None = None,
    time_col: str = "time",
    limit: int | None = None,
    bfill_leading: bool = True,
    flag_missing: bool = False,
    copy: bool = True,
) -> pl.DataFrame:
    """Sort by time_col and forward/backward fill missing values with optional missingness flags."""
    data = bdata.clone() if copy else bdata
    out = _drop_rows_if_missing(data, drop_if_missing_cols)

    if time_col and time_col in out.columns:
        out = out.sort(time_col)

    raw_cols = target_cols if target_cols is not None else out.columns
    valid_cols = [c for c in raw_cols if c in out.columns and c != time_col]
    if not valid_cols:
        return out

    missing_counts = out.select(
        [_missing_mask(out, c).sum().alias(c) for c in valid_cols]
    ).row(0, named=True)
    exprs: list[pl.Expr] = []
    for col in valid_cols:
        dtype = out.schema[col]
        if missing_counts[col] == 0:
            if dtype.is_float():
                exprs.append(pl.col(col).fill_nan(None).alias(col))
            continue
        if flag_missing:
            exprs.append(
                _missing_mask(out, col).cast(pl.Int8).alias(f"{col}_is_missing")
            )
        if (
            dtype.is_float()
            or dtype.is_integer()
            or dtype == pl.String
            or isinstance(dtype, (pl.Categorical, pl.Enum))
        ):
            exprs.append(
                _forward_fill_col(out, col, limit=limit, bfill_leading=bfill_leading)
            )

    return out.with_columns(exprs) if exprs else out


def get_numeric_cols(df: pl.DataFrame) -> list[str]:
    """Return all numeric column names in df."""
    return [c for c, dt in df.schema.items() if dt.is_numeric()]
