from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import polars as pl


def plot_p1_overview(
    df: pl.DataFrame,
    archive_end: datetime,
    gap_times: list[datetime],
    snapped_times: list[datetime],
    out_path: Path,
) -> Path:
    cols = ["aqi", "temp", "humidity", "wind_speed"]
    arch = df.filter(pl.col("time") <= archive_end)
    live = df.filter(pl.col("time") > archive_end)
    snap_df = (
        df.filter(pl.col("time").is_in(snapped_times)) if snapped_times else df.head(0)
    )
    gap_df = df.filter(pl.col("time").is_in(gap_times)) if gap_times else df.head(0)

    fig, axes = plt.subplots(len(cols), 1, figsize=(15, 10), sharex=True)
    for ax, col in zip(axes, cols):
        ax.plot(
            arch["time"].to_list(),
            arch[col].to_list(),
            color="#1b3b5c",
            linewidth=0.6,
            label="Archive",
        )
        if live.height > 0:
            ax.plot(
                live["time"].to_list(),
                live[col].to_list(),
                color="#d95f02",
                linewidth=1.6,
                label="Live",
            )
        if snap_df.height > 0:
            ax.scatter(
                snap_df["time"].to_list(),
                snap_df[col].to_list(),
                color="#e7298a",
                s=18,
                zorder=4,
                label="Snapped :15/:30/:45",
            )
        if gap_df.height > 0:
            ax.scatter(
                gap_df["time"].to_list(),
                gap_df[col].to_list(),
                color="#1b9e77",
                s=22,
                marker="x",
                zorder=5,
                label="Gap-filled",
            )
        ax.set_ylabel(col, fontsize=9)
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
        ax.legend(loc="upper right", fontsize=8, frameon=True)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.suptitle(
        "Clean Hourly Overview — Archive vs Live, Snapped & Gap-Filled Hours",
        fontsize=12,
        y=1.002,
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_p1_archive_vs_live(
    raw: pl.DataFrame, live: pl.DataFrame, out_path: Path
) -> Path:
    cols = ["aqi", "pm25", "temp", "humidity", "pressure", "wind_speed"]
    joined = raw.select(["time", *cols]).join(
        live.select(["time", *cols]), on="time", how="inner", suffix="_live"
    )

    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    axes_flat = list(axes.flat)
    if joined.height > 0:
        for ax, col in zip(axes_flat, cols):
            ax.plot(
                joined["time"].to_list(),
                joined[col].to_list(),
                color="#1b3b5c",
                label="Archive",
            )
            ax.plot(
                joined["time"].to_list(),
                joined[f"{col}_live"].to_list(),
                color="#d95f02",
                linestyle="--",
                label="Live",
            )
            ax.set_title(f"{col} (Overlap n={joined.height})", fontsize=10)
            ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
            ax.legend(fontsize=8)
        fig.suptitle("Archive vs Live — Overlapping Hours Comparison", fontsize=12)
    else:
        tail_raw = raw.tail(48)
        for ax, col in zip(axes_flat, cols):
            ax.plot(
                tail_raw["time"].to_list(),
                tail_raw[col].to_list(),
                color="#1b3b5c",
                label="Archive (last 48h)",
            )
            ax.plot(
                live["time"].to_list(),
                live[col].to_list(),
                color="#d95f02",
                marker="o",
                markersize=3,
                label="Live",
            )
            ax.set_title(f"{col} (0 overlap; boundary check)", fontsize=10)
            ax.tick_params(axis="x", rotation=25, labelsize=7)
            ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
            ax.legend(fontsize=8)
        fig.suptitle(
            "Archive vs Live — Seamless Boundary Transition (0 Overlapping Hours)",
            fontsize=12,
        )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_p2_log1p_histograms(df: pl.DataFrame, cols: list[str], out_path: Path) -> Path:
    selected = [c for c in cols if c in df.columns and f"{c}_log" in df.columns]
    if not selected:
        return out_path
    fig, axes = plt.subplots(len(selected), 2, figsize=(13, 2.3 * len(selected)))
    if len(selected) == 1:
        axes = np.array([axes])
    for idx, col in enumerate(selected):
        axes[idx, 0].hist(df[col].to_numpy(), bins=50, color="#1b3b5c", alpha=0.85)
        axes[idx, 0].set_ylabel(col, fontsize=9)
        axes[idx, 0].grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
        axes[idx, 1].hist(
            df[f"{col}_log"].to_numpy(), bins=50, color="#1b9e77", alpha=0.85
        )
        axes[idx, 1].grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
        if idx == 0:
            axes[idx, 0].set_title("Raw Distribution", fontsize=10, fontweight="bold")
            axes[idx, 1].set_title("After log1p", fontsize=10, fontweight="bold")
    fig.suptitle(
        "Skewed Features — Before vs After log1p Transform", fontsize=12, y=1.002
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_p2_yeojohnson_histograms(
    df: pl.DataFrame,
    cols: list[str],
    lambdas: dict[str, float],
    out_path: Path,
) -> Path:
    selected = [c for c in cols if c in df.columns and f"{c}_yj" in df.columns]
    if not selected:
        return out_path
    fig, axes = plt.subplots(len(selected), 2, figsize=(13, 2.3 * len(selected)))
    if len(selected) == 1:
        axes = np.array([axes])
    for idx, col in enumerate(selected):
        raw_vals = df[col].drop_nulls().to_numpy()
        yj_vals = df[f"{col}_yj"].drop_nulls().to_numpy()
        lmbda = lambdas.get(col, 0.0)
        axes[idx, 0].hist(raw_vals, bins=50, color="#1b3b5c", alpha=0.85)
        axes[idx, 0].set_ylabel(col, fontsize=9)
        axes[idx, 0].grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
        axes[idx, 1].hist(yj_vals, bins=50, color="#d95f02", alpha=0.85)
        axes[idx, 1].text(
            0.98,
            0.85,
            f"λ = {lmbda:.3f}",
            transform=axes[idx, 1].transAxes,
            ha="right",
            va="top",
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.85},
        )
        axes[idx, 1].grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
        if idx == 0:
            axes[idx, 0].set_title("Raw Distribution", fontsize=10, fontweight="bold")
            axes[idx, 1].set_title(
                "After Train-Fit Yeo-Johnson", fontsize=10, fontweight="bold"
            )
    fig.suptitle(
        "Skewed Features — Before vs After Train-Fit Yeo-Johnson Transform",
        fontsize=12,
        y=1.002,
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_p2_wind_vectors(df: pl.DataFrame, out_path: Path) -> Path:
    sample = df.sample(n=min(df.height, 10000), seed=42)
    fig, ax = plt.subplots(figsize=(7, 6))
    sc = ax.scatter(
        sample["wind_u"].to_numpy(),
        sample["wind_v"].to_numpy(),
        c=sample["wind_speed"].to_numpy(),
        cmap="viridis",
        s=6,
        alpha=0.55,
    )
    ax.axhline(0.0, color="#555555", linewidth=0.7)
    ax.axvline(0.0, color="#555555", linewidth=0.7)
    ax.set_xlabel("wind_u (m/s)")
    ax.set_ylabel("wind_v (m/s)")
    ax.set_title(
        "Wind Vector Decomposition (wind_u vs wind_v)", fontsize=11, fontweight="bold"
    )
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
    fig.colorbar(sc, ax=ax, label="wind_speed (m/s)")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_p3_single_target(df: pl.DataFrame, col: str, tgt: str, out_path: Path) -> Path:
    valid = df.select([col, tgt]).drop_nulls()
    sample = valid.sample(n=min(valid.height, 8000), seed=42)
    x, y = sample[col].to_numpy(), sample[tgt].to_numpy()
    lo, hi = float(min(x.min(), y.min())), float(max(x.max(), y.max()))
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.scatter(x, y, s=6, alpha=0.3, color="#1b3b5c", label="Observed (t vs t+24)")
    ax.plot(
        [lo, hi],
        [lo, hi],
        color="#d95f02",
        linestyle="--",
        linewidth=1.6,
        label="Value-at-t baseline (y = x)",
    )
    ax.set_xlabel(f"{col} at t")
    ax.set_ylabel(f"{tgt} at t+24")
    ax.set_title(
        f"{col}: Issue-Time Value vs 24h Target", fontsize=11, fontweight="bold"
    )
    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
    ax.legend(fontsize=8)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_p3_row_nulls(
    df: pl.DataFrame,
    feature_names: list[str],
    non_cond_targets: list[str],
    out_path: Path,
) -> Path:
    feat_nulls = df.select(
        pl.sum_horizontal(
            [pl.col(c).is_null().cast(pl.Int32) for c in feature_names]
        ).alias("n")
    )["n"].to_numpy()
    tgt_nulls = df.select(
        pl.sum_horizontal(
            [pl.col(c).is_null().cast(pl.Int32) for c in non_cond_targets]
        ).alias("n")
    )["n"].to_numpy()
    idx = np.arange(df.height)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    axes[0].plot(
        idx[:120],
        feat_nulls[:120],
        color="#1b3b5c",
        linewidth=1.5,
        label="Feature nulls",
    )
    axes[0].axvline(
        48, color="#d95f02", linestyle="--", label="Warm-up cutoff (row 48)"
    )
    axes[0].set_title("First 120 Rows (Warm-Up Region)", fontsize=10, fontweight="bold")
    axes[0].set_xlabel("Row index")
    axes[0].set_ylabel("Null columns per row")
    axes[0].grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
    axes[0].legend(fontsize=8)

    axes[1].plot(
        idx[-120:],
        tgt_nulls[-120:],
        color="#1b9e77",
        linewidth=1.5,
        label="Target nulls",
    )
    axes[1].axvline(
        df.height - 24, color="#d95f02", linestyle="--", label="Last 24h cutoff"
    )
    axes[1].set_title("Last 120 Rows (Horizon Tail)", fontsize=10, fontweight="bold")
    axes[1].set_xlabel("Row index")
    axes[1].set_ylabel("Null target columns per row")
    axes[1].grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
    axes[1].legend(fontsize=8)

    fig.suptitle(
        "Nulls per Row — Warm-Up (First 48h) & Target Horizon Tail (Last 24h)",
        fontsize=12,
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path
