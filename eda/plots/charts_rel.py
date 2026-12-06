from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import seaborn as sns

from eda.core.constants import MONTH_LABELS, RAIN_THRESHOLD


def plot_corr_heatmaps(df: pl.DataFrame, cols: list[str], out_path: Path) -> Path:
    selected = [c for c in cols if c in df.columns and df.schema[c].is_numeric()]
    pdf = df.select(selected).to_pandas()
    p_corr = pdf.corr(method="pearson")
    s_corr = pdf.corr(method="spearman")

    fig, axes = plt.subplots(1, 2, figsize=(18, 7.5))
    sns.heatmap(
        p_corr,
        cmap="coolwarm",
        vmin=-1.0,
        vmax=1.0,
        square=True,
        ax=axes[0],
        cbar_kws={"shrink": 0.75},
    )
    axes[0].set_title("Pearson Correlation Matrix", fontsize=11, fontweight="bold")
    axes[0].tick_params(axis="x", rotation=45, labelsize=8)
    axes[0].tick_params(axis="y", labelsize=8)

    sns.heatmap(
        s_corr,
        cmap="coolwarm",
        vmin=-1.0,
        vmax=1.0,
        square=True,
        ax=axes[1],
        cbar_kws={"shrink": 0.75},
    )
    axes[1].set_title(
        "Spearman Rank Correlation Matrix", fontsize=11, fontweight="bold"
    )
    axes[1].tick_params(axis="x", rotation=45, labelsize=8)
    axes[1].tick_params(axis="y", labelsize=8)

    fig.suptitle(
        "Pairwise Linear (Pearson) vs Monotonic (Spearman) Correlations", fontsize=13
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_lagged_cross_corr(
    df: pl.DataFrame,
    target_col: str,
    drivers: list[str],
    out_path: Path,
    max_lag: int = 48,
) -> Path:
    ordered = df.sort("time")
    y = ordered[target_col].cast(pl.Float64).to_numpy()
    lags = np.arange(0, max_lag + 1)
    fig, (ax_lag, ax_peak) = plt.subplots(
        1, 2, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1.5, 1]}
    )
    peaks: list[tuple[str, float, int]] = []

    for drv in drivers:
        if drv not in ordered.columns:
            continue
        x = ordered[drv].cast(pl.Float64).to_numpy()
        vals = []
        for lag in lags:
            xs = x[: len(x) - lag] if lag > 0 else x
            ys = y[lag:] if lag > 0 else y
            c = (
                float(np.corrcoef(xs, ys)[0, 1])
                if np.std(xs) > 0 and np.std(ys) > 0
                else 0.0
            )
            vals.append(c)
        ax_lag.plot(lags, vals, linewidth=1.6, label=drv)
        best_i = int(np.argmax(np.abs(vals)))
        peaks.append((drv, vals[best_i], int(lags[best_i])))

    ax_lag.axhline(0.0, color="#333333", linewidth=0.8)
    ax_lag.set_xlabel("Driver Lead Lag (hours)")
    ax_lag.set_ylabel(f"Pearson r with {target_col}")
    ax_lag.set_title(
        f"Lagged Cross-Correlation (0–{max_lag}h) vs {target_col}",
        fontsize=10,
        fontweight="bold",
    )
    ax_lag.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
    ax_lag.legend(fontsize=8, ncol=2)

    peaks.sort(key=lambda t: abs(t[1]))
    names = [f"{d} (lag {l}h)" for d, _, l in peaks]
    corrs = [v for _, v, _ in peaks]
    colors = ["#1b9e77" if v >= 0 else "#d95f02" for v in corrs]
    ax_peak.barh(names, corrs, color=colors, alpha=0.85)
    ax_peak.axvline(0.0, color="#333333", linewidth=0.8)
    ax_peak.set_xlabel("Peak Pearson r")
    ax_peak.set_title(
        f"Strongest Lead Lag per Driver ({target_col})", fontsize=10, fontweight="bold"
    )
    ax_peak.grid(True, axis="x", linestyle="--", linewidth=0.4, alpha=0.5)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_operational_checks(df: pl.DataFrame, out_path: Path) -> Path:
    ordered = df.sort("time")
    rain_m = (
        ordered.with_columns(
            pl.col("time").dt.month().alias("month"),
            (pl.col("rain_mm") >= RAIN_THRESHOLD).cast(pl.Float64).alias("wet"),
        )
        .group_by("month")
        .agg((pl.col("wet").mean() * 100.0).alias("wet_pct"))
        .sort("month")
    )
    delta_24h = (
        (ordered["aqi"].shift(-24) - ordered["aqi"]).abs().drop_nulls().to_numpy()
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    axes[0].bar(
        rain_m["month"].to_list(),
        rain_m["wet_pct"].to_list(),
        color="#2b5c8f",
        alpha=0.85,
    )
    axes[0].set_xticks(list(range(1, 13)))
    axes[0].set_xticklabels(MONTH_LABELS, fontsize=8)
    axes[0].set_ylabel("Rain Event Rate (% hours >= 0.1 mm)")
    axes[0].set_title(
        "Monthly Rain Frequency (20× Monsoon Swing)", fontsize=10, fontweight="bold"
    )
    axes[0].grid(True, axis="y", linestyle="--", linewidth=0.4, alpha=0.5)

    sns.histplot(x=delta_24h, bins=45, kde=True, color="#d95f02", ax=axes[1])
    med_d = float(np.median(delta_24h))
    axes[1].axvline(
        med_d,
        color="#1b3b5c",
        linestyle="--",
        linewidth=1.4,
        label=f"Median |Δ24h| = {med_d:.1f}",
    )
    axes[1].set_xlabel("|AQI(t+24) - AQI(t)|")
    axes[1].set_title(
        "24-Hour AQI Movement Distribution", fontsize=10, fontweight="bold"
    )
    axes[1].grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
    axes[1].legend(fontsize=8)

    fig.suptitle(
        "Target-Specific Operational Checks (Rain Seasonality & 24h AQI Dynamics)",
        fontsize=12,
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_leakage_matrix(out_path: Path) -> Path:
    targets = [
        "aqi",
        "temp",
        "humidity",
        "uv_index",
        "wind_speed",
        "raining",
        "rain_mm",
    ]
    features = [
        "pm25",
        "pm10",
        "no2",
        "co",
        "so2",
        "o3",
        "dust",
        "aod",
        "feels_like",
        "dew_point",
        "uv_clear_sky",
        "shortwave_rad",
        "wind_gust",
        "rain_mm",
        "raining",
        "weather_code",
    ]
    leaky_pairs = {
        ("aqi", "pm25"),
        ("aqi", "pm10"),
        ("aqi", "no2"),
        ("aqi", "co"),
        ("aqi", "so2"),
        ("aqi", "o3"),
        ("aqi", "dust"),
        ("aqi", "aod"),
        ("temp", "feels_like"),
        ("temp", "dew_point"),
        ("humidity", "feels_like"),
        ("humidity", "dew_point"),
        ("uv_index", "uv_clear_sky"),
        ("uv_index", "shortwave_rad"),
        ("wind_speed", "wind_gust"),
        ("wind_speed", "feels_like"),
        ("raining", "rain_mm"),
        ("raining", "weather_code"),
        ("rain_mm", "raining"),
        ("rain_mm", "weather_code"),
    }
    mat = pd.DataFrame(
        [[1 if (t, f) in leaky_pairs else 0 for f in features] for t in targets],
        index=targets,
        columns=features,
    )
    fig, ax = plt.subplots(figsize=(14, 4.6))
    sns.heatmap(
        mat,
        cmap=["#e8f1f5", "#d9381e"],
        cbar=False,
        linewidths=0.5,
        linecolor="#ffffff",
        annot=True,
        fmt="d",
        ax=ax,
    )
    ax.set_title(
        "Same-Timestamp Target–Feature Leakage Matrix (1 = Banned at t+h)",
        fontsize=11,
        fontweight="bold",
    )
    ax.tick_params(axis="x", rotation=40, labelsize=8)
    ax.tick_params(axis="y", labelsize=9)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_lag_heatmap(
    df: pl.DataFrame,
    target_col: str,
    drivers: list[str],
    out_path: Path,
    max_lag: int = 48,
) -> Path:
    ordered = df.sort("time")
    y = ordered[target_col].cast(pl.Float64).to_numpy()
    lags = list(range(0, max_lag + 1, 3))
    valid_drivers = [d for d in drivers if d in ordered.columns]
    mat = []
    for drv in valid_drivers:
        x = ordered[drv].cast(pl.Float64).to_numpy()
        row = []
        for lag in lags:
            xs = x[: len(x) - lag] if lag > 0 else x
            ys = y[lag:] if lag > 0 else y
            row.append(
                float(np.corrcoef(xs, ys)[0, 1])
                if np.std(xs) > 0 and np.std(ys) > 0
                else 0.0
            )
        mat.append(row)
    hdf = pd.DataFrame(mat, index=valid_drivers, columns=[f"{l}h" for l in lags])
    fig, ax = plt.subplots(figsize=(15, max(3.6, len(valid_drivers) * 0.55)))
    sns.heatmap(
        hdf,
        cmap="coolwarm",
        vmin=-0.8,
        vmax=0.8,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7},
        ax=ax,
    )
    ax.set_title(
        f"Lagged Cross-Correlation Heatmap (0–{max_lag}h) vs {target_col}",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_xlabel("Driver Lead Lag")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path
