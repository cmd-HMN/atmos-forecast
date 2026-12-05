from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import polars as pl

from eda.analysis.temporal import add_time_parts
from eda.core.constants import MONTH_LABELS, SEASONS, WEEKDAY_LABELS, YEAR_COLORS


def _profile_stats(df: pl.DataFrame, col: str, group_col: str) -> pl.DataFrame:
    return (
        df.group_by(group_col)
        .agg(
            pl.col(col).quantile(0.10).alias("p10"),
            pl.col(col).quantile(0.25).alias("q25"),
            pl.col(col).median().alias("median"),
            pl.col(col).quantile(0.75).alias("q75"),
            pl.col(col).quantile(0.90).alias("p90"),
        )
        .sort(group_col)
    )


def _draw_band_ax(
    ax: plt.Axes,
    stats: pl.DataFrame,
    group_col: str,
    title: str | None,
    ylabel: str | None,
    ticks: list[int],
    labels: list[str],
) -> None:
    x = stats[group_col].to_list()
    ax.fill_between(x, stats["p10"].to_list(), stats["p90"].to_list(), color="#2b5c8f", alpha=0.12, label="10–90%")
    ax.fill_between(x, stats["q25"].to_list(), stats["q75"].to_list(), color="#2b5c8f", alpha=0.28, label="IQR (25–75%)")
    ax.plot(x, stats["median"].to_list(), color="#1b3b5c", linewidth=1.8, marker="o", markersize=3, label="Median")
    if title:
        ax.set_title(title, fontsize=10, fontweight="bold")
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9)
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=8)
    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)


def plot_temporal_profiles(df: pl.DataFrame, cols: list[str], out_path: Path, title: str) -> Path:
    selected = [c for c in cols if c in df.columns]
    enriched = add_time_parts(df)
    hour_ticks = list(range(0, 24, 3))
    specs = [
        ("Daily Profile (Hour)", "hour", hour_ticks, [f"{h:02d}" for h in hour_ticks]),
        ("Weekly Profile (Weekday)", "weekday", list(range(1, 8)), WEEKDAY_LABELS),
        ("Monthly Profile (Month)", "month", list(range(1, 13)), MONTH_LABELS),
    ]
    fig, axes = plt.subplots(len(selected), 3, figsize=(16, 2.4 * len(selected)), squeeze=False)
    for r_idx, col in enumerate(selected):
        for c_idx, (hdr, gcol, ticks, labels) in enumerate(specs):
            stats = _profile_stats(enriched, col, gcol)
            _draw_band_ax(axes[r_idx, c_idx], stats, gcol, hdr if r_idx == 0 else None, col if c_idx == 0 else None, ticks, labels)
    axes[0, -1].legend(loc="upper right", fontsize=8, frameon=True)
    fig.suptitle(title, fontsize=12, y=1.003)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path




def plot_seasonal_daily_profiles(df: pl.DataFrame, cols: list[str], out_path: Path) -> Path:
    selected = [c for c in cols if c in df.columns]
    enriched = add_time_parts(df)
    hour_ticks = list(range(0, 24, 4))
    hour_labels = [f"{h:02d}" for h in hour_ticks]
    fig, axes = plt.subplots(len(selected), 4, figsize=(17, 2.4 * len(selected)), sharey="row", squeeze=False)
    for r_idx, col in enumerate(selected):
        for c_idx, season in enumerate(SEASONS):
            sub = enriched.filter(pl.col("season") == season)
            stats = _profile_stats(sub, col, "hour")
            _draw_band_ax(axes[r_idx, c_idx], stats, "hour", season if r_idx == 0 else None, col if c_idx == 0 else None, hour_ticks, hour_labels)
    axes[0, -1].legend(loc="upper right", fontsize=8, frameon=True)
    fig.suptitle("Daily Profile by Season — Median, IQR, and 10–90% Spread", fontsize=12, y=1.003)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path




def plot_yoy_smog(df: pl.DataFrame, cols: list[str], out_path: Path, smooth_hours: int = 72) -> Path:
    selected = [c for c in cols if c in df.columns]
    enriched = add_time_parts(df).with_columns(pl.col("time").dt.day().alias("day")).sort("time")
    years = sorted(enriched["year"].unique().to_list())
    fig, axes = plt.subplots(len(selected), 2, figsize=(16, 2.6 * len(selected)), squeeze=False)

    for r_idx, col in enumerate(selected):
        m_stats = (
            enriched.group_by(["year", "month"])
            .agg(pl.col(col).quantile(0.25).alias("q25"), pl.col(col).median().alias("median"), pl.col(col).quantile(0.75).alias("q75"))
            .sort(["year", "month"])
        )
        for idx, yr in enumerate(years):
            sub = m_stats.filter(pl.col("year") == yr)
            color = YEAR_COLORS[idx % len(YEAR_COLORS)]
            x = sub["month"].to_list()
            axes[r_idx, 0].fill_between(x, sub["q25"].to_list(), sub["q75"].to_list(), color=color, alpha=0.10)
            axes[r_idx, 0].plot(x, sub["median"].to_list(), color=color, linewidth=1.7, marker="o", markersize=3, label=str(yr))
        axes[r_idx, 0].set_xticks(list(range(1, 13)))
        axes[r_idx, 0].set_xticklabels(MONTH_LABELS, fontsize=8)
        axes[r_idx, 0].set_ylabel(col, fontsize=9)
        axes[r_idx, 0].grid(True, linestyle="--", linewidth=0.4, alpha=0.5)

        smog = (
            enriched.filter(pl.col("month").is_in([10, 11, 12, 1, 2]))
            .with_columns(
                pl.when(pl.col("month") >= 10).then(pl.col("year")).otherwise(pl.col("year") - 1).alias("sy"),
                pl.datetime(pl.when(pl.col("month") >= 10).then(1999).otherwise(2000), pl.col("month"), pl.col("day"), pl.col("hour")).alias("aligned"),
            )
            .with_columns(
                pl.format("{}-{}", pl.col("sy"), (pl.col("sy") + 1).mod(100).cast(pl.String).str.zfill(2)).alias("label"),
                pl.col(col).rolling_median(window_size=smooth_hours, center=True, min_samples=1).over("sy").alias("smoothed"),
            )
        )
        for idx, lbl in enumerate(smog["label"].unique(maintain_order=True).to_list()):
            sub = smog.filter(pl.col("label") == lbl)
            axes[r_idx, 1].plot(sub["aligned"].to_list(), sub["smoothed"].to_list(), color=YEAR_COLORS[idx % len(YEAR_COLORS)], linewidth=1.5, label=lbl)
        axes[r_idx, 1].xaxis.set_major_locator(mdates.MonthLocator())
        axes[r_idx, 1].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        axes[r_idx, 1].grid(True, linestyle="--", linewidth=0.4, alpha=0.5)

    axes[0, 0].set_title("Calendar Month Overlay (Median & IQR)", fontsize=10, fontweight="bold")
    axes[0, 1].set_title(f"Smog Season Overlay: Oct–Feb ({smooth_hours}h Rolling Median)", fontsize=10, fontweight="bold")
    axes[0, 0].legend(loc="upper left", fontsize=8, ncol=2)
    axes[0, 1].legend(loc="upper right", fontsize=8)
    fig.suptitle("Year-over-Year Smog Season Comparison", fontsize=12, y=1.003)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path




def plot_rolling_stationarity(df: pl.DataFrame, cols: list[str], out_path: Path, window_hours: int = 720) -> Path:
    selected = [c for c in cols if c in df.columns]
    ordered = df.sort("time")
    times = ordered["time"].to_list()
    fig, axes = plt.subplots(len(selected), 2, figsize=(16, 2.4 * len(selected)), sharex=True, squeeze=False)
    for r_idx, col in enumerate(selected):
        rm = ordered[col].cast(pl.Float64).rolling_mean(window_size=window_hours).to_list()
        rs = ordered[col].cast(pl.Float64).rolling_std(window_size=window_hours).to_list()
        axes[r_idx, 0].plot(times, rm, color="#1b3b5c", linewidth=1.0)
        axes[r_idx, 0].set_ylabel(col, fontsize=9)
        axes[r_idx, 0].grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
        axes[r_idx, 1].plot(times, rs, color="#d95f02", linewidth=1.0)
        axes[r_idx, 1].grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
    axes[0, 0].set_title(f"Rolling Mean ({window_hours}h / 30d)", fontsize=10, fontweight="bold")
    axes[0, 1].set_title(f"Rolling Std ({window_hours}h / 30d)", fontsize=10, fontweight="bold")
    axes[-1, 0].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axes[-1, 1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.suptitle("Rolling Mean & Rolling Standard Deviation (Variance Stability Check)", fontsize=12, y=1.003)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_acf_correlogram(df: pl.DataFrame, cols: list[str], out_path: Path, nlags: int = 168) -> Path:
    selected = [c for c in cols if c in df.columns]
    ordered = df.sort("time")
    lags = list(range(1, nlags + 1))
    day_marks = list(range(24, nlags + 1, 24))
    fig, axes = plt.subplots(len(selected), 1, figsize=(15, 2.5 * len(selected)), sharex=True, squeeze=False)
    for r_idx, col in enumerate(selected):
        ax = axes[r_idx, 0]
        arr = ordered[col].cast(pl.Float64).to_numpy()
        arr = arr - arr.mean()
        denom = float((arr ** 2).sum())
        vals = [float((arr[:-k] * arr[k:]).sum() / denom) if denom > 0 else 0.0 for k in lags]
        band = 1.96 / (len(arr) ** 0.5)
        for mark in day_marks:
            ax.axvline(mark, color="#888888", linestyle=":", linewidth=0.8, alpha=0.65)
        ax.axhspan(-band, band, color="#1b3b5c", alpha=0.15)
        ax.axhline(0.0, color="#333333", linewidth=0.8)
        ax.vlines(lags, 0.0, vals, color="#1b3b5c", linewidth=1.0, alpha=0.85)
        ax.set_ylabel(col, fontsize=9)
        ax.set_xticks([0] + day_marks)
        ax.grid(True, axis="y", linestyle="--", linewidth=0.4, alpha=0.5)
    axes[-1, 0].set_xlabel("Lag (hours)", fontsize=9)
    fig.suptitle("Autocorrelation (ACF, 1–168h) — 24h Harmonics Marked", fontsize=12, y=1.003)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path
