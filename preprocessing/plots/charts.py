from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import polars as pl


def plot_p1_overview(
    df: pl.DataFrame,
    archive_end: datetime,
    snapped_times: list[datetime],
    out_path: Path,
) -> Path:
    cols = ["aqi", "temp", "humidity", "wind_speed"]
    arch = df.filter(pl.col("time") <= archive_end)
    live = df.filter(pl.col("time") > archive_end)
    snap_df = df.filter(pl.col("time").is_in(snapped_times)) if snapped_times else df.head(0)

    fig, axes = plt.subplots(len(cols), 1, figsize=(14, 9), sharex=True)
    for ax, col in zip(axes, cols):
        ax.plot(arch["time"].to_list(), arch[col].to_list(), color="#1b3b5c", linewidth=0.6, label="Archive")
        if live.height > 0:
            ax.plot(live["time"].to_list(), live[col].to_list(), color="#d95f02", linewidth=1.6, label="Live")
        if snap_df.height > 0:
            ax.scatter(snap_df["time"].to_list(), snap_df[col].to_list(), color="#e7298a", s=16, zorder=4, label="Snapped :15")
        ax.set_ylabel(col, fontsize=9)
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
        ax.legend(loc="upper right", fontsize=8)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.suptitle("Clean Hourly Overview — Archive vs Live & Snapped Rows", fontsize=12, y=1.002)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_p2_wind_vectors(df: pl.DataFrame, out_path: Path) -> Path:
    sample = df.sample(n=min(df.height, 8000), seed=42)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sc = ax.scatter(sample["wind_u"].to_numpy(), sample["wind_v"].to_numpy(), c=sample["wind_speed"].to_numpy(), cmap="viridis", s=6, alpha=0.55)
    ax.axhline(0.0, color="#555555", linewidth=0.7)
    ax.axvline(0.0, color="#555555", linewidth=0.7)
    ax.set_xlabel("wind_u (m/s)")
    ax.set_ylabel("wind_v (m/s)")
    ax.set_title("Wind Vector Decomposition (wind_u vs wind_v)", fontsize=11, fontweight="bold")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
    fig.colorbar(sc, ax=ax, label="wind_speed (m/s)")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_p3_t_vs_target(df: pl.DataFrame, out_path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (col, tgt) in zip(axes, [("aqi", "y_aqi"), ("temp", "y_temp")]):
        valid = df.select([col, tgt]).drop_nulls().sample(n=min(df.height, 6000), seed=42)
        x, y = valid[col].to_numpy(), valid[tgt].to_numpy()
        lo, hi = float(min(x.min(), y.min())), float(max(x.max(), y.max()))
        ax.scatter(x, y, s=6, alpha=0.3, color="#1b3b5c", label="Observed")
        ax.plot([lo, hi], [lo, hi], color="#d95f02", linestyle="--", linewidth=1.5, label="Baseline (y=x)")
        ax.set_xlabel(f"{col} at t")
        ax.set_ylabel(f"{tgt} at t+24")
        ax.set_title(f"{col} vs {tgt}", fontsize=10, fontweight="bold")
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
        ax.legend(fontsize=8)
    fig.suptitle("Issue-Time Features vs 24h Targets", fontsize=12)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_p4_splits(splits: dict[str, pl.DataFrame], out_path: Path) -> Path:
    cols = ["aqi", "temp", "wind_speed"]
    colors = {"train": "#1b3b5c", "val": "#1b9e77", "test": "#d95f02"}
    fig, axes = plt.subplots(len(cols), 1, figsize=(15, 8.5), sharex=True)
    smog_windows = [(datetime(yr, 11, 1, tzinfo=timezone.utc), datetime(yr + 1, 1, 31, 23, tzinfo=timezone.utc)) for yr in range(2022, 2026)]
    t_end_tr, t_start_va = splits["train"]["time"].max(), splits["val"]["time"].min()
    t_end_va, t_start_te = splits["val"]["time"].max(), splits["test"]["time"].min()

    for ax_idx, (ax, col) in enumerate(zip(axes, cols)):
        for s_idx, (s0, s1) in enumerate(smog_windows):
            ax.axvspan(s0, s1, color="#7570b3", alpha=0.10, label="Nov–Jan Smog" if (ax_idx == 0 and s_idx == 0) else None)
        ax.axvspan(t_end_tr, t_start_va, color="#e7298a", alpha=0.35, label="48h Gap" if ax_idx == 0 else None)
        ax.axvspan(t_end_va, t_start_te, color="#e7298a", alpha=0.35)
        for name in ("train", "val", "test"):
            ax.plot(splits[name]["time"].to_list(), splits[name][col].to_list(), color=colors[name], linewidth=0.6, label=name.capitalize() if ax_idx == 0 else None)
        ax.set_ylabel(col, fontsize=9)
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
    axes[0].legend(loc="upper right", fontsize=8, ncol=5)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.suptitle("Chronological Splits (Train / Val / Test) with 48h Gaps & Nov–Jan Smog", fontsize=12, y=1.002)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_p4_baseline_rmse(metrics: dict[str, dict[str, dict[str, float]]], out_path: Path) -> Path:
    targets = ["y_aqi", "y_temp", "y_humidity", "y_uv_index", "y_wind_speed", "y_wind_u", "y_wind_v"]
    x = np.arange(len(targets))
    width = 0.27
    colors = {"train": "#1b3b5c", "val": "#1b9e77", "test": "#d95f02"}
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for offset, name in zip([-width, 0.0, width], ("train", "val", "test")):
        ax.bar(x + offset, [metrics[name][t]["rmse"] for t in targets], width=width, color=colors[name], label=name.capitalize())
    ax.set_xticks(x)
    ax.set_xticklabels(targets, rotation=20)
    ax.set_ylabel("Baseline RMSE (original units)")
    ax.set_title("Value-at-t Persistence Baseline RMSE by Target & Split", fontsize=11, fontweight="bold")
    ax.grid(True, axis="y", linestyle="--", linewidth=0.4, alpha=0.5)
    ax.legend(fontsize=9)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path
