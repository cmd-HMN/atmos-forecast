from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import polars as pl


def plot_p4_splits(splits: dict[str, pl.DataFrame], out_path: Path) -> Path:
    cols = ["aqi", "temp", "wind_speed"]
    colors = {"train": "#1b3b5c", "val": "#1b9e77", "test": "#d95f02"}
    fig, axes = plt.subplots(len(cols), 1, figsize=(16, 9.5), sharex=True)
    smog_windows = [
        (datetime(yr, 11, 1, tzinfo=UTC), datetime(yr + 1, 1, 31, 23, tzinfo=UTC))
        for yr in range(2022, 2026)
    ]
    t_end_tr, t_start_va = splits["train"]["time"].max(), splits["val"]["time"].min()
    t_end_va, t_start_te = splits["val"]["time"].max(), splits["test"]["time"].min()

    for ax_idx, (ax, col) in enumerate(zip(axes, cols)):
        for s_idx, (s0, s1) in enumerate(smog_windows):
            ax.axvspan(
                s0,
                s1,
                color="#7570b3",
                alpha=0.10,
                label="Nov–Jan Smog" if (ax_idx == 0 and s_idx == 0) else None,
            )
        ax.axvspan(
            t_end_tr,
            t_start_va,
            color="#e7298a",
            alpha=0.35,
            label="48h Gap" if ax_idx == 0 else None,
        )
        ax.axvspan(t_end_va, t_start_te, color="#e7298a", alpha=0.35)
        for boundary in (t_end_tr, t_start_va, t_end_va, t_start_te):
            ax.axvline(boundary, color="#333333", linestyle="--", linewidth=0.9)
        for name in ("train", "val", "test"):
            ax.plot(
                splits[name]["time"].to_list(),
                splits[name][col].to_list(),
                color=colors[name],
                linewidth=0.6,
                label=name.capitalize() if ax_idx == 0 else None,
            )
        ax.set_ylabel(col, fontsize=9)
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
    axes[0].legend(loc="upper right", fontsize=8, ncol=5, frameon=True)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.suptitle(
        "Chronological Train / Val / Test Splits with 48h Embargo Gaps & Nov–Jan Smog Seasons",
        fontsize=12,
        y=1.002,
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_p4_rows_per_month(splits: dict[str, pl.DataFrame], out_path: Path) -> Path:
    months = list(range(1, 13))
    month_labels = [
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
    x = np.arange(12)
    width = 0.27
    colors = {"train": "#1b3b5c", "val": "#1b9e77", "test": "#d95f02"}

    fig, ax = plt.subplots(figsize=(13, 4.5))
    for offset, name in zip([-width, 0.0, width], ("train", "val", "test")):
        counts_map = dict(
            splits[name]
            .group_by(pl.col("time").dt.month().alias("m"))
            .len()
            .iter_rows()
        )
        ax.bar(
            x + offset,
            [counts_map.get(m, 0) for m in months],
            width=width,
            color=colors[name],
            label=name.capitalize(),
        )
    ax.set_xticks(x)
    ax.set_xticklabels(month_labels)
    ax.set_ylabel("Hourly Rows")
    ax.set_title("Rows per Split per Calendar Month", fontsize=11, fontweight="bold")
    ax.grid(True, axis="y", linestyle="--", linewidth=0.4, alpha=0.5)
    ax.legend(fontsize=9)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_p4_split_distributions(
    splits: dict[str, pl.DataFrame], out_path: Path
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    names = ["train", "val", "test"]
    for ax, col in zip(axes, ["aqi", "wind_speed"]):
        data_list = [splits[n][col].to_numpy() for n in names]
        bp = ax.boxplot(
            data_list,
            tick_labels=[n.capitalize() for n in names],
            patch_artist=True,
            showfliers=False,
        )
        for patch, color in zip(bp["boxes"], ["#1b3b5c", "#1b9e77", "#d95f02"]):
            patch.set_facecolor(color)
            patch.set_alpha(0.65)
        ax.set_title(f"Per-Split Distribution: {col}", fontsize=10, fontweight="bold")
        ax.set_ylabel(col)
        ax.grid(True, axis="y", linestyle="--", linewidth=0.4, alpha=0.5)
    fig.suptitle(
        "Target Stability (AQI) vs Multi-Year Regime Drift (Wind Speed)", fontsize=12
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_p4_baseline_rmse(
    metrics: dict[str, dict[str, dict[str, float]]], out_path: Path
) -> Path:
    targets = [
        "y_aqi",
        "y_temp",
        "y_humidity",
        "y_uv_index",
        "y_wind_speed",
        "y_wind_u",
        "y_wind_v",
    ]
    x = np.arange(len(targets))
    width = 0.27
    colors = {"train": "#1b3b5c", "val": "#1b9e77", "test": "#d95f02"}
    fig, ax = plt.subplots(figsize=(13, 4.8))
    for offset, name in zip([-width, 0.0, width], ("train", "val", "test")):
        ax.bar(
            x + offset,
            [metrics[name][t]["rmse"] for t in targets],
            width=width,
            color=colors[name],
            label=name.capitalize(),
        )
    ax.set_xticks(x)
    ax.set_xticklabels(targets, rotation=20)
    ax.set_ylabel("Baseline RMSE (original units)")
    ax.set_title(
        "Value-at-t Persistence Baseline RMSE by Target & Split",
        fontsize=11,
        fontweight="bold",
    )
    ax.grid(True, axis="y", linestyle="--", linewidth=0.4, alpha=0.5)
    ax.legend(fontsize=9)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path
