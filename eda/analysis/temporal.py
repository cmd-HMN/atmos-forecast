import warnings
from typing import Any

import numpy as np
import polars as pl
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.seasonal import MSTL
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf


def add_time_parts(df: pl.DataFrame, time_col: str = "time") -> pl.DataFrame:
    month = pl.col(time_col).dt.month()
    season = (
        pl.when(month.is_in([12, 1, 2]))
        .then(pl.lit("Winter (DJF)"))
        .when(month.is_in([3, 4, 5]))
        .then(pl.lit("Spring (MAM)"))
        .when(month.is_in([6, 7, 8]))
        .then(pl.lit("Summer (JJA)"))
        .otherwise(pl.lit("Autumn (SON)"))
    )
    return df.with_columns(
        pl.col(time_col).dt.hour().alias("hour"),
        pl.col(time_col).dt.weekday().alias("weekday"),
        month.alias("month"),
        pl.col(time_col).dt.year().alias("year"),
        season.alias("season"),
    )


def diurnal_and_seasonal_summary(
    df: pl.DataFrame, cols: list[str]
) -> list[dict[str, Any]]:
    enriched = add_time_parts(df)
    rows: list[dict[str, Any]] = []
    for col in cols:
        if col not in enriched.columns:
            continue
        hr = enriched.group_by("hour").agg(pl.col(col).median().alias("m")).sort("m")
        wk = enriched.group_by("weekday").agg(pl.col(col).median().alias("m")).sort("m")
        mo = enriched.group_by("month").agg(pl.col(col).median().alias("m")).sort("m")
        wk_mean = max(float(np.mean(wk["m"].to_numpy())), 1e-6)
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


def yoy_smog_summary(df: pl.DataFrame, col: str = "aqi") -> list[dict[str, Any]]:
    if col not in df.columns:
        return []
    enriched = add_time_parts(df)
    smog = enriched.filter(pl.col("month").is_in([10, 11, 12, 1, 2])).with_columns(
        pl.when(pl.col("month") >= 10)
        .then(pl.col("year"))
        .otherwise(pl.col("year") - 1)
        .alias("season_year")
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


def mstl_variance_report(
    df: pl.DataFrame, cols: list[str], time_col: str = "time"
) -> tuple[dict[str, pl.DataFrame], list[dict[str, Any]]]:
    ordered = df.sort(time_col)
    decomps: dict[str, pl.DataFrame] = {}
    rows: list[dict[str, Any]] = []
    for col in cols:
        if col not in ordered.columns:
            continue
        y = ordered[col].cast(pl.Float64).to_numpy()
        res = MSTL(
            y,
            periods=[24, 168],
            iterate=2,
            stl_kwargs={"seasonal_jump": 12, "trend_jump": 12},
        ).fit()
        s_daily = res.seasonal[:, 0]
        s_weekly = res.seasonal[:, 1]
        s_total = s_daily + s_weekly
        decomps[col] = pl.DataFrame(
            {
                time_col: ordered[time_col],
                "observed": y,
                "trend": res.trend,
                "seasonal_daily": s_daily,
                "seasonal_weekly": s_weekly,
                "seasonal_total": s_total,
                "resid": res.resid,
            }
        )
        v_obs = max(float(np.var(y, ddof=1)), 1e-12)
        v_t = float(np.var(res.trend, ddof=1))
        v_d = float(np.var(s_daily, ddof=1))
        v_w = float(np.var(s_weekly, ddof=1))
        v_s = float(np.var(s_total, ddof=1))
        v_r = float(np.var(res.resid, ddof=1))
        v_sum = max(v_t + v_d + v_w + v_r, 1e-12)
        rows.append(
            {
                "column": col,
                "trend_share_pct": round(100.0 * v_t / v_sum, 2),
                "daily_24h_share_pct": round(100.0 * v_d / v_sum, 2),
                "weekly_168h_share_pct": round(100.0 * v_w / v_sum, 2),
                "seasonality_total_pct": round(100.0 * (v_d + v_w) / v_sum, 2),
                "residual_share_pct": round(100.0 * v_r / v_sum, 2),
                "trend_vs_obs_pct": round(100.0 * v_t / v_obs, 2),
                "seas_vs_obs_pct": round(100.0 * v_s / v_obs, 2),
                "resid_vs_obs_pct": round(100.0 * v_r / v_obs, 2),
            }
        )
    return decomps, rows


def compute_acf_pacf(
    df: pl.DataFrame, cols: list[str], nlags: int = 168
) -> tuple[dict[str, dict[str, np.ndarray]], list[dict[str, Any]]]:
    ordered = df.sort("time")
    stats_map: dict[str, dict[str, np.ndarray]] = {}
    rows: list[dict[str, Any]] = []
    for col in cols:
        if col not in ordered.columns:
            continue
        y = ordered[col].cast(pl.Float64).to_numpy()
        eff_lags = min(nlags, max(1, len(y) // 2 - 2))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            acf_res: Any = acf(y, nlags=eff_lags, alpha=0.05, fft=True)
            pacf_res: Any = pacf(y, nlags=eff_lags, alpha=0.05, method="ywadjusted")
        acf_v, acf_ci = acf_res
        pacf_v, pacf_ci = pacf_res
        a_v, a_b = acf_v[1:], (acf_ci[:, 1] - acf_v)[1:]
        p_v, p_b = pacf_v[1:], (pacf_ci[:, 1] - pacf_v)[1:]
        stats_map[col] = {
            "lags": np.arange(1, eff_lags + 1),
            "acf": a_v,
            "acf_band": a_b,
            "pacf": p_v,
            "pacf_band": p_b,
        }
        below = np.where(np.abs(a_v) < 0.2)[0]
        first_below = int(below[0] + 1) if len(below) > 0 else None
        day_lags = [h for h in range(24, eff_lags + 1, 24)]
        sig_days = [h for h in day_lags if abs(p_v[h - 1]) > p_b[h - 1]]
        rows.append(
            {
                "column": col,
                "acf_1h": round(float(a_v[0]), 3),
                "acf_24h": round(float(a_v[23]), 3) if eff_lags >= 24 else None,
                "acf_48h": round(float(a_v[47]), 3) if eff_lags >= 48 else None,
                "acf_168h": round(float(a_v[167]), 3) if eff_lags >= 168 else None,
                "first_below_02": first_below,
                "sig_24h_pacf": str(sig_days),
            }
        )
    return stats_map, rows


def lag_autocorr_summary(
    df: pl.DataFrame, cols: list[str], lags: tuple[int, ...] = (1, 24, 48, 168)
) -> list[dict[str, Any]]:
    _, rows = compute_acf_pacf(df, cols, nlags=max(lags))
    return rows


def _adf_kpss_single(y: np.ndarray) -> dict[str, Any]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InterpolationWarning)
        warnings.simplefilter("ignore", FutureWarning)
        adf_s, adf_p, *_ = adfuller(y, autolag="AIC")
        kpss_s, kpss_p, *_ = kpss(y, regression="c", nlags="auto")
    adf_ok, kpss_ok = adf_p < 0.05, kpss_p >= 0.05
    if adf_ok and kpss_ok:
        verdict = "stationary"
    elif not adf_ok and not kpss_ok:
        verdict = "non_stationary (unit_root)"
    elif adf_ok and not kpss_ok:
        verdict = "cycle_or_trend_stationary"
    else:
        verdict = "inconclusive"
    return {
        "adf_stat": round(float(adf_s), 3),
        "adf_p": round(float(adf_p), 4),
        "kpss_stat": round(float(kpss_s), 3),
        "kpss_p": round(float(kpss_p), 4),
        "verdict": verdict,
    }


def stationarity_report(
    df: pl.DataFrame, cols: list[str], decomps: dict[str, pl.DataFrame] | None = None
) -> list[dict[str, Any]]:
    ordered = df.sort("time")
    rows: list[dict[str, Any]] = []
    for col in cols:
        if col not in ordered.columns:
            continue
        rows.append(
            {
                "column": col,
                "series": "raw",
                **_adf_kpss_single(ordered[col].cast(pl.Float64).to_numpy()),
            }
        )
        if decomps and col in decomps:
            comp = decomps[col]
            y_deseas = (comp["observed"] - comp["seasonal_total"]).to_numpy()
            rows.append(
                {
                    "column": col,
                    "series": "deseasonalized",
                    **_adf_kpss_single(y_deseas),
                }
            )
    return rows
