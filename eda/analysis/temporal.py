import numpy as np
import polars as pl


def add_time_parts(df: pl.DataFrame, time_col: str = "time") -> pl.DataFrame:
    month = pl.col(time_col).dt.month()
    season = (
        pl.when(month.is_in([12, 1, 2])).then(pl.lit("Winter (DJF)"))
        .when(month.is_in([3, 4, 5])).then(pl.lit("Spring (MAM)"))
        .when(month.is_in([6, 7, 8])).then(pl.lit("Summer (JJA)"))
        .otherwise(pl.lit("Autumn (SON)"))
    )
    return df.with_columns(
        pl.col(time_col).dt.hour().alias("hour"),
        pl.col(time_col).dt.weekday().alias("weekday"),
        month.alias("month"),
        pl.col(time_col).dt.year().alias("year"),
        season.alias("season"),
    )


def diurnal_and_seasonal_summary(df: pl.DataFrame, cols: list[str]) -> list[dict[str, object]]:
    enriched = add_time_parts(df)
    rows: list[dict[str, object]] = []
    for col in cols:
        if col not in enriched.columns:
            continue
        hr = enriched.group_by("hour").agg(pl.col(col).median().alias("m")).sort("m")
        wk = enriched.group_by("weekday").agg(pl.col(col).median().alias("m")).sort("m")
        mo = enriched.group_by("month").agg(pl.col(col).median().alias("m")).sort("m")
        wk_mean = max(float(wk["m"].mean()), 1e-6)
        wk_spread = round(100.0 * (float(wk["m"][-1]) - float(wk["m"][0])) / wk_mean, 1)
        rows.append(
            {
                "column": col,
                "hour_min": f"{int(hr['hour'][0]):02d}h ({float(hr['m'][0]):.1f})",
                "hour_max": f"{int(hr['hour'][-1]):02d}h ({float(hr['m'][-1]):.1f})",
                "weekday_spread_pct": wk_spread,
                "month_min": f"M{int(mo['month'][0]):02d} ({float(mo['m'][0]):.1f})",
                "month_max": f"M{int(mo['month'][-1]):02d} ({float(mo['m'][-1]):.1f})",
            }
        )
    return rows


def yoy_smog_summary(df: pl.DataFrame, col: str = "aqi") -> list[dict[str, object]]:
    if col not in df.columns:
        return []
    enriched = add_time_parts(df)
    smog = enriched.filter(pl.col("month").is_in([10, 11, 12, 1, 2])).with_columns(
        pl.when(pl.col("month") >= 10).then(pl.col("year")).otherwise(pl.col("year") - 1).alias("season_year")
    )
    grouped = (
        smog.group_by("season_year")
        .agg(
            pl.len().alias("hours"),
            pl.col(col).median().alias("median"),
            pl.col(col).quantile(0.90).alias("p90"),
        )
        .sort("season_year")
    )
    return [
        {
            "season": f"{int(r['season_year'])}-{str(int(r['season_year']) + 1)[-2:]}",
            "hours": int(r["hours"]),
            "median": round(float(r["median"]), 1),
            "p90": round(float(r["p90"]), 1),
        }
        for r in grouped.iter_rows(named=True)
    ]


def lag_autocorr_summary(df: pl.DataFrame, cols: list[str], lags: tuple[int, ...] = (1, 24, 48, 168)) -> list[dict[str, object]]:
    ordered = df.sort("time")
    rows: list[dict[str, object]] = []
    for col in cols:
        if col not in ordered.columns:
            continue
        arr = ordered[col].cast(pl.Float64).to_numpy()
        arr = arr - np.nanmean(arr)
        denom = float(np.nansum(arr ** 2))
        entry: dict[str, object] = {"column": col}
        for lag in lags:
            if len(arr) <= lag or denom <= 0:
                entry[f"acf_{lag}h"] = None
            else:
                num = float(np.nansum(arr[:-lag] * arr[lag:]))
                entry[f"acf_{lag}h"] = round(num / denom, 3)
        rows.append(entry)
    return rows
