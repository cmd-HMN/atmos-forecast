from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from model.explain.shap_runner import EXPLAIN_SPECS


def plot_shap_global(
    shap_results: dict[str, dict[str, Any]],
    model_key: str,
    out_path: Path,
    top_k: int = 10,
) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), dpi=140)
    fig.suptitle(
        f"Global SHAP Top-{top_k} Drivers — {model_key} (mean |SHAP|)",
        fontsize=14,
        fontweight="bold",
    )
    for ax, (level_key, _, title) in zip(axes.flat, EXPLAIN_SPECS, strict=True):
        rows = shap_results[level_key]["global_top"][::-1]
        ax.barh(
            [r["feature"] for r in rows],
            [r["mean_abs_shap"] for r in rows],
            color="#386cb0",
            alpha=0.88,
        )
        ax.set_title(
            f"{title} ({shap_results[level_key]['estimator_key']})",
            fontsize=10,
            fontweight="bold",
        )
        ax.set_xlabel("Mean |SHAP|", fontsize=8.5)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(axis="x", linestyle=":", alpha=0.45)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_shap_local(
    shap_results: dict[str, dict[str, Any]],
    model_key: str,
    out_path: Path,
) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), dpi=140)
    fig.suptitle(
        f"Local SHAP Attribution (Latest Forecast) — {model_key}",
        fontsize=14,
        fontweight="bold",
    )
    for ax, (level_key, _, title) in zip(axes.flat, EXPLAIN_SPECS, strict=True):
        rows = shap_results[level_key]["local_top"][::-1]
        vals = [r["shap_value"] for r in rows]
        colors = ["#386cb0" if v >= 0 else "#d95f02" for v in vals]
        ax.barh([r["feature"] for r in rows], vals, color=colors, alpha=0.9)
        ax.axvline(0.0, color="#333333", linewidth=0.9)
        ax.set_title(f"{title} (+ up / - down)", fontsize=10, fontweight="bold")
        ax.set_xlabel("Signed SHAP contribution", fontsize=8.5)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(axis="x", linestyle=":", alpha=0.45)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_shap_beeswarm(
    sv_eval: np.ndarray,
    x_eval: np.ndarray,
    feature_cols: list[str],
    model_key: str,
    out_path: Path,
    target: str = "y_aqi",
) -> Path:
    import shap

    plt.figure(figsize=(10, 6), dpi=140)
    shap.summary_plot(
        sv_eval,
        x_eval,
        feature_names=feature_cols,
        max_display=15,
        show=False,
    )
    plt.title(f"SHAP Beeswarm — {target} ({model_key})", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    return out_path


def plot_lime_local(
    lime_results: dict[str, dict[str, Any]],
    model_key: str,
    out_path: Path,
) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), dpi=140)
    fig.suptitle(
        f"Local LIME Attribution (Latest Forecast) — {model_key}",
        fontsize=14,
        fontweight="bold",
    )
    for ax, (level_key, _, title) in zip(axes.flat, EXPLAIN_SPECS, strict=True):
        rows = lime_results[level_key]["local_top"][::-1]
        vals = [r["weight"] for r in rows]
        colors = ["#1b9e77" if v >= 0 else "#e7298a" for v in vals]
        ax.barh([r["feature"] for r in rows], vals, color=colors, alpha=0.9)
        ax.axvline(0.0, color="#333333", linewidth=0.9)
        ax.set_title(f"{title} (LIME)", fontsize=10, fontweight="bold")
        ax.set_xlabel("LIME local weight", fontsize=8.5)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(axis="x", linestyle=":", alpha=0.45)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_shap_vs_lime_agreement(
    agreement_rows: list[dict[str, Any]],
    model_key: str,
    out_path: Path,
    top_k: int = 10,
) -> Path:
    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=140)
    targets = [r["target"] for r in agreement_rows]
    pcts = [float(r["overlap_pct"]) for r in agreement_rows]
    bars = ax.bar(targets, pcts, color="#7570b3", alpha=0.9)
    ax.set_ylim(0, 110)
    ax.set_ylabel(f"Top-{top_k} Feature Overlap (%)")
    ax.set_title(
        f"SHAP vs LIME Local Top-{top_k} Agreement — {model_key}",
        fontweight="bold",
    )
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    for bar, pct in zip(bars, pcts, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            pct + 2.5,
            f"{pct:.0f}%",
            ha="center",
            fontsize=9,
        )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path
