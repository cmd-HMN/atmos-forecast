from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from eda.analysis.quality import flag_spikes
from eda.analysis.temporal import add_time_parts
from eda.core.constants import MONTH_LABELS, YEAR_COLORS


def plot_log1p_distributions(df: pl.DataFrame, cols: list[str], out_path: Path) -> Path:
    selected = [c for c in cols if c in df.columns][:6]
    fig, axes = plt.subplots(len(selected), 2, figsize=(12, 2.2 * len(selected)))
    if len(selected) == 1:
        axes = np.array([axes])
    for idx, col in enumerate(selected):
        raw = df[col].cast(pl.Float64).drop_nulls().to_numpy()
        logged = np.log1p(np.clip(raw, 0.0, None))
        axes[idx, 0].hist(raw, bins=45, color="#1b3b5c", alpha=0.85)
        axes[idx, 0].set_ylabel(col, fontsize=9)
        axes[idx, 0].grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
        axes[idx, 1].hist(logged, bins=45, color="#1b9e77", alpha=0.85)
        axes[idx, 1].grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
        if idx == 0:
            axes[idx, 0].set_title("Raw Distribution", fontsize=10, fontweight="bold")
            axes[idx, 1].set_title("After log1p", fontsize=10, fontweight="bold")
    fig.suptitle("Skewed Distributions — Raw vs log1p", fontsize=12, y=1.002)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_spikes_overview(df: pl.DataFrame, cols: list[str], out_path: Path) -> Path:
    selected = [c for c in cols if c in df.columns][:4]
    flagged = flag_spikes(df, selected)
    times = flagged["time"].to_list()
    fig, axes = plt.subplots(len(selected), 1, figsize=(14, 2.4 * len(selected)), sharex=True)
    if len(selected) == 1:
        axes = [axes]
    for ax, col in zip(axes, selected):
        ax.plot(times, flagged[col].to_list(), color="#1b3b5c", linewidth=0.6, label=col)
        sp = flagged.filter(pl.col(f"{col}_spike"))
        if sp.height > 0:
            ax.scatter(sp["time"].to_list(), sp[col].to_list(), color="#d95f02", s=14, zorder=3, label=f"spikes ({sp.height})")
        ax.set_ylabel(col, fontsize=9)
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
        ax.legend(loc="upper right", fontsize=8)
    fig.suptitle("Rolling-MAD Flagged Spikes Overview", fontsize=12, y=1.002)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_temporal_profiles(df: pl.DataFrame, cols: list[str], out_path: Path) -> Path:
    selected = [c for c in cols if c in df.columns][:4]
    enriched = add_time_parts(df)
    fig, axes = plt.subplots(len(selected), 2, figsize=(13, 2.5 * len(selected)))
    if len(selected) == 1:
        axes = np.array([axes])
    for idx, col in enumerate(selected):
        hr = enriched.group_by("hour").agg(pl.col(col).median().alias("m")).sort("hour")
        mo = enriched.group_by("month").agg(pl.col(col).median().alias("m")).sort("month")
        axes[idx, 0].plot(hr["hour"].to_list(), hr["m"].to_list(), color="#1b3b5c", marker="o", markersize=3)
        axes[idx, 0].set_ylabel(col, fontsize=9)
        axes[idx, 0].grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
        axes[idx, 1].plot(mo["month"].to_list(), mo["m"].to_list(), color="#d95f02", marker="o", markersize=3)
        axes[idx, 1].set_xticks(list(range(1, 13)))
        axes[idx, 1].set_xticklabels(MONTH_LABELS, fontsize=8)
        axes[idx, 1].grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
        if idx == 0:
            axes[idx, 0].set_title("Hourly Median Profile", fontsize=10, fontweight="bold")
            axes[idx, 1].set_title("Monthly Median Profile", fontsize=10, fontweight="bold")
    fig.suptitle("Diurnal & Annual Temporal Profiles", fontsize=12, y=1.002)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_correlation_heatmap(df: pl.DataFrame, cols: list[str], out_path: Path) -> Path:
    selected = [c for c in cols if c in df.columns and df.schema[c].is_numeric()]
    mat = df.select(selected).to_numpy().astype(np.float64)
    corr = np.corrcoef(mat, rowvar=False)
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    ax.set_xticks(range(len(selected)))
    ax.set_yticks(range(len(selected)))
    ax.set_xticklabels(selected, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(selected, fontsize=8)
    ax.set_title("Pearson Correlation Matrix", fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_yoy_smog(df: pl.DataFrame, out_path: Path) -> Path:
    enriched = add_time_parts(df)
    years = sorted(enriched["year"].unique().to_list())
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for idx, yr in enumerate(years):
        sub = (
            enriched.filter(pl.col("year") == yr)
            .group_by("month")
            .agg(pl.col("aqi").median().alias("m"))
            .sort("month")
        )
        ax.plot(
            sub["month"].to_list(),
            sub["m"].to_list(),
            color=YEAR_COLORS[idx % len(YEAR_COLORS)],
            marker="o",
            linewidth=1.7,
            label=str(yr),
        )
    ax.set_xticks(list(range(1, 13)))
    ax.set_xticklabels(MONTH_LABELS)
    ax.set_ylabel("Median AQI")
    ax.set_title("Year-over-Year Monthly Median AQI", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
    ax.legend(fontsize=8)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path
