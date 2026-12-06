from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from model.core.data import KPI_TARGETS


def plot_leaderboard_rmse(leaderboard_df: pl.DataFrame, out_path: Path) -> Path:
    models = leaderboard_df["model"].to_list()
    short_labels = [
        m.replace("linear_", "").replace("_tab_scaled", "").replace("_tab_raw", "")
        for m in models
    ]
    kpi_cols = [
        f"{t}_rmse" for t in KPI_TARGETS if f"{t}_rmse" in leaderboard_df.columns
    ]
    fig, axes = plt.subplots(3, 3, figsize=(15, 9))
    palette = ["#555555", "#7570b3", "#1b9e77", "#d95f02", "#1b3b5c", "#e7298a"]
    for ax, col in zip(axes.ravel(), kpi_cols):
        vals = [float(v) for v in leaderboard_df[col].to_list()]
        colors = [palette[i % len(palette)] for i in range(len(vals))]
        bars = ax.bar(short_labels, vals, color=colors)
        ax.bar_label(bars, fmt="%.2f", fontsize=7.5, padding=2)
        ax.set_title(
            col.replace("_rmse", " (Test RMSE)"), fontsize=9.5, fontweight="bold"
        )
        ax.tick_params(axis="x", rotation=20, labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(y=0.18)
    for ax in axes.ravel()[len(kpi_cols) :]:
        ax.set_visible(False)
    fig.suptitle(
        "Test-Split RMSE Leaderboard — Persistence vs Registered Models",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_champion_vs_persistence(
    comparison_df: pl.DataFrame,
    champion_name: str,
    out_path: Path,
) -> Path:
    test_rmse = comparison_df.filter(
        (pl.col("split") == "test") & (pl.col("metric") == "rmse")
    )
    targets = test_rmse["target"].to_list()
    gains = [-float(v) for v in test_rmse["pct_change"].to_list()]
    y_pos = np.arange(len(targets))
    colors = ["#1b9e77" if g > 0 else "#d9381e" for g in gains]

    fig, ax = plt.subplots(figsize=(10, 5.2))
    bars = ax.barh(y_pos, gains, color=colors, alpha=0.9)
    ax.bar_label(bars, fmt="%.1f%%", padding=4, fontsize=8.5)
    ax.axvline(0.0, color="#333333", linewidth=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(targets, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Test RMSE Reduction vs 24h Persistence (%) — Higher is Better")
    ax.set_title(
        f"Champion ({champion_name}) vs 24h Persistence Baseline",
        fontsize=11,
        fontweight="bold",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, axis="x", linestyle="--", linewidth=0.4, alpha=0.5)
    ax.margins(x=0.16)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path
