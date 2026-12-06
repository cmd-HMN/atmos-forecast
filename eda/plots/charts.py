from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy import stats

from eda.analysis.quality import flag_spikes


def plot_time_continuity(df: pl.DataFrame, out_path: Path) -> Path:
    ordered = df.sort("time")
    t_min, t_max = ordered["time"][0], ordered["time"][-1]
    full_grid = (
        pl.datetime_range(t_min, t_max, interval="1h", eager=True)
        .alias("time")
        .to_frame()
    )
    present = (
        ordered.select(pl.col("time").dt.truncate("1h").alias("time"))
        .unique()
        .with_columns(pl.lit(1).alias("ok"))
    )
    merged = full_grid.join(present, on="time", how="left").with_columns(
        pl.col("ok").fill_null(0)
    )
    pdf = merged.with_columns(
        pl.col("time").dt.date().alias("date"),
        pl.col("time").dt.hour().alias("hour"),
    ).to_pandas()
    piv = pdf.pivot_table(index="hour", columns="date", values="ok", fill_value=0)
    n_days = piv.shape[1]
    fig, ax = plt.subplots(figsize=(min(20.0, max(11.0, n_days * 0.014)), 4.2))
    cmap = ListedColormap(["#d9381e", "#2b5c8f"])
    ax.imshow(
        piv.values, aspect="auto", cmap=cmap, vmin=0, vmax=1, interpolation="nearest"
    )
    ax.set_yticks(list(range(0, 24, 3)))
    ax.set_yticklabels([f"{h:02d}:00" for h in range(0, 24, 3)], fontsize=8)
    step = max(1, n_days // 12)
    xticks = list(range(0, n_days, step))
    ax.set_xticks(xticks)
    ax.set_xticklabels(
        [str(piv.columns[i])[:7] for i in xticks], rotation=30, fontsize=8
    )
    ax.set_ylabel("Hour of Day")
    ax.set_xlabel("Date")
    ax.set_title(
        "Hourly Timestamp Availability Heatmap (24h × Calendar Day)",
        fontsize=11,
        fontweight="bold",
    )
    legend_handles = [
        Patch(facecolor="#2b5c8f", label="Present"),
        Patch(facecolor="#d9381e", label="Missing"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", fontsize=8, frameon=True)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_numeric_distributions(
    df: pl.DataFrame, cols: list[str], out_path: Path
) -> Path:
    selected = [c for c in cols if c in df.columns and df.schema[c].is_numeric()]
    n_cols = 3
    n_rows = int(np.ceil(len(selected) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 3.0 * n_rows), squeeze=False)
    axes_flat = list(axes.flat)
    for ax, col in zip(axes_flat, selected):
        arr = df[col].cast(pl.Float64).drop_nulls().to_numpy()
        sns.histplot(
            x=arr, kde=len(np.unique(arr)) > 1, bins=30, color="#2b5c8f", ax=ax
        )
        ax.set_title(col, fontsize=10, fontweight="bold")
        ax.set_xlabel("")
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
    for ax in axes_flat[len(selected) :]:
        ax.axis("off")
    fig.suptitle("Numerical Feature Distributions (Raw)", fontsize=12, y=1.003)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_qq_grid(df: pl.DataFrame, cols: list[str], out_path: Path) -> Path:
    selected = [c for c in cols if c in df.columns]
    n_cols = 3
    n_rows = int(np.ceil(len(selected) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 3.6 * n_rows), squeeze=False)
    axes_flat = list(axes.flat)
    for ax, col in zip(axes_flat, selected):
        arr = df[col].cast(pl.Float64).drop_nulls().to_numpy()
        stats.probplot(arr, dist="norm", plot=ax)
        ax.set_title(col, fontsize=10, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
    for ax in axes_flat[len(selected) :]:
        ax.axis("off")
    fig.suptitle("Normal Q-Q Plots (Key Numerical Features)", fontsize=12, y=1.003)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_log1p_distributions(df: pl.DataFrame, cols: list[str], out_path: Path) -> Path:
    selected = [c for c in cols if c in df.columns]
    fig, axes = plt.subplots(
        len(selected), 3, figsize=(15, 2.2 * len(selected)), squeeze=False
    )
    for idx, col in enumerate(selected):
        raw = df[col].cast(pl.Float64).drop_nulls().to_numpy()
        logged = np.log1p(np.clip(raw, 0.0, None))
        yj_vals = (
            np.asarray(stats.yeojohnson(raw)[0], dtype=np.float64)
            if len(np.unique(raw)) > 1
            else raw
        )
        sns.histplot(
            x=raw,
            kde=len(np.unique(raw)) > 1,
            bins=35,
            color="#1b3b5c",
            ax=axes[idx, 0],
        )
        sns.histplot(
            x=yj_vals,
            kde=len(np.unique(yj_vals)) > 1,
            bins=35,
            color="#7570b3",
            ax=axes[idx, 1],
        )
        sns.histplot(
            x=logged,
            kde=len(np.unique(logged)) > 1,
            bins=35,
            color="#1b9e77",
            ax=axes[idx, 2],
        )
        axes[idx, 0].set_ylabel(col, fontsize=9)
        for c_i in range(3):
            if c_i > 0:
                axes[idx, c_i].set_ylabel("")
            axes[idx, c_i].set_xlabel("")
            axes[idx, c_i].grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
        if idx == 0:
            axes[idx, 0].set_title("Raw Distribution", fontsize=10, fontweight="bold")
            axes[idx, 1].set_title("After Yeo-Johnson", fontsize=10, fontweight="bold")
            axes[idx, 2].set_title(
                "After log1p (Chosen)", fontsize=10, fontweight="bold"
            )
    fig.suptitle(
        "Skewed Features — Raw vs Yeo-Johnson vs log1p Comparison", fontsize=12, y=1.002
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_categorical_bins(df: pl.DataFrame, out_path: Path) -> Path:
    binned = df.with_columns(
        pl.col("aqi")
        .cut(
            [50, 100, 150, 200, 300],
            labels=[
                "good",
                "moderate",
                "usg",
                "unhealthy",
                "very_unhealthy",
                "hazardous",
            ],
        )
        .alias("aqi_bin"),
        pl.col("uv_index")
        .cut([2, 5, 7, 10], labels=["low", "moderate", "high", "very_high", "extreme"])
        .alias("uv_bin"),
        pl.col("rain_mm")
        .cut([0, 2.5, 7.6], labels=["none", "light", "moderate", "heavy"])
        .alias("rain_bin"),
        pl.col("cloud_cover")
        .cut([10, 50, 90], labels=["clear", "partly", "mostly", "overcast"])
        .alias("cloud_bin"),
        pl.col("wind_speed")
        .cut(
            [1.5, 5.5, 10.8, 17.2],
            labels=["calm", "light", "moderate", "strong", "gale"],
        )
        .alias("wind_bin"),
    )
    bin_cols = ["aqi_bin", "uv_bin", "rain_bin", "cloud_bin", "wind_bin"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
    axes_flat = list(axes.flat)
    for ax, col in zip(axes_flat, bin_cols):
        counts = binned[col].cast(pl.String).value_counts().sort("count")
        labels = counts[col].to_list()
        vals = counts["count"].to_list()
        total = max(sum(vals), 1)
        ax.barh(labels, vals, color="#2b5c8f", alpha=0.85)
        for i, v in enumerate(vals):
            ax.text(v, i, f" {100.0 * v / total:.1f}%", va="center", fontsize=8)
        ax.set_title(col, fontsize=10, fontweight="bold")
        ax.grid(True, axis="x", linestyle="--", linewidth=0.4, alpha=0.5)
    axes_flat[-1].axis("off")
    fig.suptitle("Domain-Binned Categorical Distributions", fontsize=12, y=1.005)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_spikes_overview(df: pl.DataFrame, cols: list[str], out_path: Path) -> Path:
    selected = [c for c in cols if c in df.columns]
    flagged = flag_spikes(df, selected)
    times = flagged["time"].to_list()
    fig, axes = plt.subplots(
        len(selected), 1, figsize=(15, 2.1 * len(selected)), sharex=True
    )
    if len(selected) == 1:
        axes = [axes]
    for ax, col in zip(axes, selected):
        ax.plot(
            times,
            flagged[col].to_list(),
            color="#2b5c8f",
            linewidth=0.6,
            alpha=0.85,
            label=col,
        )
        sp = flagged.filter(pl.col(f"{col}_spike"))
        if sp.height > 0:
            ax.scatter(
                sp["time"].to_list(),
                sp[col].to_list(),
                color="#d9381e",
                s=14,
                zorder=3,
                label=f"spike ({sp.height})",
            )
        ax.set_ylabel(col, fontsize=9)
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
        ax.legend(loc="upper right", fontsize=8, frameon=True)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.suptitle("Time Series & Rolling-MAD Flagged Spikes", fontsize=12, y=1.002)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path
