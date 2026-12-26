"""Generate publication-grade light-theme figures for reports/report.pdf."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path("/home/death_note/Projects/AgentWeather/reports/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
    }
)


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    facecolor: str = "#F8FAFC",
    edgecolor: str = "#334155",
    title_color: str = "#0F172A",
    sub_color: str = "#334155",
    title_size: float = 8.8,
    sub_size: float = 7.4,
    lw: float = 1.15,
    radius: float = 0.015,
) -> None:
    box = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.004,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(
            x + w / 2,
            y + h * 0.66,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            zorder=4,
        )
        ax.text(
            x + w / 2,
            y + h * 0.28,
            subtitle,
            ha="center",
            va="center",
            fontsize=sub_size,
            color=sub_color,
            linespacing=1.22,
            zorder=4,
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            zorder=4,
        )


def _arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = "#475569",
    lw: float = 1.25,
    rad: float = 0.0,
    ls: str = "-",
) -> None:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>,head_width=0.22,head_length=0.32",
            color=color,
            lw=lw,
            linestyle=ls,
            connectionstyle=f"arc3,rad={rad}",
        ),
        zorder=5,
    )


def make_fig1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(11.2, 5.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Layer bands (extra top header space so arrows never cross headers)
    bands = [
        (0.01, 0.77, 0.98, 0.22, "#EFF6FF", "#93C5FD", "1. Data Ingestion & Feature Store"),
        (0.01, 0.51, 0.98, 0.23, "#F0FDF4", "#86EFAC", "2. Causal Preprocessing, EDA & Multi-Family Modeling"),
        (0.01, 0.25, 0.98, 0.23, "#FFFBEB", "#FCD34D", "3. Isolated Public Gateway (atmos), Tools & Autonomous LangGraph Agents"),
        (0.01, 0.01, 0.98, 0.21, "#F8FAFC", "#CBD5E1", "4. Production Serving, Caching & Observability"),
    ]
    for bx, by, bw, bh, fc, ec, label in bands:
        rect = mpatches.FancyBboxPatch(
            (bx, by),
            bw,
            bh,
            boxstyle="round,pad=0.002,rounding_size=0.012",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.0,
            zorder=1,
        )
        ax.add_patch(rect)
        ax.text(
            bx + 0.012,
            by + bh - 0.015,
            label,
            fontsize=8.2,
            fontweight="bold",
            color="#1E293B",
            ha="left",
            va="top",
            zorder=2,
        )

    # Row 1: Ingestion
    _draw_box(ax, 0.03, 0.79, 0.21, 0.14, "Open-Meteo APIs (CC BY 4.0)", "ERA5 Weather + CAMS Air Quality\nGFS/ICON Live (37,824h, 0% nulls)", "#FFFFFF", "#2563EB")
    _draw_box(ax, 0.28, 0.79, 0.21, 0.14, "Ingestion & Parity (data/)", "UTC :15 snap, 24h causal bridge\n429h archive-vs-live parity audit", "#FFFFFF", "#2563EB")
    _draw_box(ax, 0.53, 0.79, 0.20, 0.14, "Hopsworks Feature Store", "4 MB chunked REST sync\nRaw, processed, models & ledgers", "#FFFFFF", "#0D9488")
    _draw_box(ax, 0.77, 0.79, 0.20, 0.14, "EDA Diagnostics (eda/)", "MSTL (<4.62% wk), ADF/KPSS,\nPSI drift & leakage bans (19 charts)", "#FFFFFF", "#2563EB")

    _arrow(ax, 0.24, 0.86, 0.28, 0.86, "#2563EB")
    _arrow(ax, 0.49, 0.86, 0.53, 0.86, "#0D9488")
    _arrow(ax, 0.73, 0.86, 0.77, 0.86, "#2563EB")

    # Row 2: Preprocessing & Modeling
    _draw_box(ax, 0.03, 0.53, 0.23, 0.14, "4-Stage Preprocessing", "154 causal features, 158 bound fixes\n48h embargo splits -> 4 exports", "#FFFFFF", "#16A34A")
    _draw_box(ax, 0.30, 0.53, 0.25, 0.14, "5-Family ModelRegistry (22)", "Baseline, Statistical, Deep (72h),\nGBDT, Cross-Family SLSQP Hybrid", "#FFFFFF", "#16A34A")
    _draw_box(ax, 0.59, 0.53, 0.18, 0.14, "Champion Selector", "Val-only promotion + 3 gates\nhybrid_k4 (+18.58% Test)", "#DCFCE7", "#15803D")
    _draw_box(ax, 0.80, 0.53, 0.17, 0.14, "SHAP & LIME Audit", "Linear, TreeSHAP & LIME\nZero-leakage verification", "#FFFFFF", "#16A34A")

    # Clean vertical drop arrows that stay clear of left-aligned band titles
    _arrow(ax, 0.385, 0.79, 0.385, 0.74, "#16A34A", lw=1.1)
    ax.plot([0.385, 0.20, 0.20], [0.74, 0.74, 0.675], color="#16A34A", lw=1.1, zorder=5)
    _arrow(ax, 0.20, 0.69, 0.20, 0.67, "#16A34A", lw=1.1)
    _arrow(ax, 0.26, 0.60, 0.30, 0.60, "#16A34A")
    _arrow(ax, 0.55, 0.60, 0.59, 0.60, "#16A34A")
    _arrow(ax, 0.77, 0.60, 0.80, 0.60, "#16A34A")

    # Row 3: Gateway & Agents
    _draw_box(ax, 0.03, 0.27, 0.20, 0.14, "atmos Facade + tools/", "Single public Python/CLI API\nAST-tested isolation boundary", "#FFFFFF", "#D97706")
    _draw_box(ax, 0.27, 0.27, 0.15, 0.14, "1. Forecast Node", "24h hourly curve\n5-family JSON cache", "#FFFFFF", "#D97706")
    _draw_box(ax, 0.45, 0.27, 0.15, 0.14, "2. Alert Node", "6 hazard rules\n3-audience guidance", "#FFFFFF", "#D97706")
    _draw_box(ax, 0.63, 0.27, 0.16, 0.14, "3. Drift Node", "Same-season PSI &\n2-tier adaptive retrain", "#FEF3C7", "#B45309")
    _draw_box(ax, 0.82, 0.27, 0.15, 0.14, "4. Report Node", "Conditional briefing\n2x3 chart + Markdown", "#FFFFFF", "#D97706")

    ax.plot([0.68, 0.68, 0.13], [0.53, 0.495, 0.495], color="#B45309", lw=1.1, zorder=5)
    _arrow(ax, 0.13, 0.495, 0.13, 0.41, "#B45309", lw=1.1)
    _arrow(ax, 0.23, 0.34, 0.27, 0.34, "#D97706")
    _arrow(ax, 0.42, 0.34, 0.45, 0.34, "#D97706")
    _arrow(ax, 0.60, 0.34, 0.63, 0.34, "#D97706")
    _arrow(ax, 0.79, 0.34, 0.82, 0.34, "#D97706")

    # Row 4: Production Serving
    _draw_box(ax, 0.03, 0.03, 0.22, 0.13, "JSONL Forecast Ledger", "forecasts, alerts, drift, reports\nMatured forecast evaluation", "#FFFFFF", "#475569")
    _draw_box(ax, 0.29, 0.03, 0.22, 0.13, "HF Spaces (FastAPI + Gradio)", "Private Space, 2 vCPU CPU-safe\n60 KB pre-computed cache (<1 ms)", "#FFFFFF", "#475569")
    _draw_box(ax, 0.55, 0.03, 0.20, 0.13, "Next.js 16 on Vercel", "SSR proxy (no exposed HF_TOKEN)\n6 family pills + live telemetry", "#FFFFFF", "#0F172A")
    _draw_box(ax, 0.79, 0.03, 0.18, 0.13, "Cron & GitHub Sync", "Hourly/daily 23:15 PKT triggers\nAuto-commits daily briefings", "#FFFFFF", "#475569")

    ax.plot([0.345, 0.345, 0.14], [0.27, 0.235, 0.235], color="#475569", lw=1.1, zorder=5)
    _arrow(ax, 0.14, 0.235, 0.14, 0.16, "#475569", lw=1.1)
    ax.plot([0.71, 0.71, 0.40], [0.27, 0.235, 0.235], color="#475569", lw=1.1, zorder=5)
    _arrow(ax, 0.40, 0.235, 0.40, 0.16, "#475569", lw=1.1)
    _arrow(ax, 0.51, 0.095, 0.55, 0.095, "#0F172A")
    _arrow(ax, 0.895, 0.27, 0.895, 0.16, "#475569", lw=1.1)

    plt.tight_layout(pad=0.2)
    fig.savefig(OUT_DIR / "fig1_system_architecture.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig1_system_architecture.png", bbox_inches="tight")
    plt.close(fig)


def make_fig2_preprocess_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(11.0, 4.3))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Stage 1..4 boxes across top
    stages = [
        (0.02, 0.62, 0.21, 0.30, "Stage 1: Ingest & Clean", "32 raw cols -> 22 clean cols\nUTC :15 snap (27 raw, 14 live)\n158 physical bound fixes\nCausal ffill (limit=3h; 0 filled)\nDrop 12 collinear/constant cols", "#EFF6FF", "#2563EB"),
        (0.27, 0.62, 0.21, 0.30, "Stage 2: Base Features", "21 core sensors retained\nwind_u / wind_v vectors\n9 log1p + 9 train-fit YJ (no rain)\nCyclical hour/month + 4x inter.\nPast-only 30d wind anomaly", "#F0FDF4", "#16A34A"),
        (0.52, 0.62, 0.21, 0.30, "Stage 3: Lags & Targets", "64 causal lags (1..48h; no 168h)\n26 rolling stats + rain recency\n14 short-term diffs -> 154 feats\n9 KPIs + 5 deltas at t+24h\nassert_no_leakage() guard", "#FFFBEB", "#D97706"),
        (0.77, 0.62, 0.21, 0.30, "Stage 4: Splits & Scaling", "Chronological splits + 48h gaps:\nTrain: 17,501h (Sep22-Aug24)\nVal:    8,712h (Sep24-Aug25)\nTest:  11,443h (Sep25-Dec26)\nTrain-only StandardScaler & YJ", "#FDF2F8", "#DB2777"),
    ]
    for x, y, w, h, t, s, fc, ec in stages:
        _draw_box(ax, x, y, w, h, t, s, fc, ec, title_size=8.6, sub_size=7.0)

    _arrow(ax, 0.23, 0.77, 0.27, 0.77, "#334155")
    _arrow(ax, 0.48, 0.77, 0.52, 0.77, "#334155")
    _arrow(ax, 0.73, 0.77, 0.77, 0.77, "#334155")

    # Timeline bar in middle
    ax.text(0.02, 0.52, "Chronological Split & 48-Hour Embargo Timeline (Every split contains >= 1 full Nov-Jan Lahore smog season):", fontsize=8.3, fontweight="bold", color="#1E293B")
    ax.add_patch(mpatches.Rectangle((0.02, 0.41), 0.44, 0.08, facecolor="#DBEAFE", edgecolor="#2563EB", lw=1.0))
    ax.text(0.24, 0.45, "TRAIN: 17,501h (4,416 smog h) | 2022-09 -> 2024-08", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#1E3A8A")
    ax.add_patch(mpatches.Rectangle((0.465, 0.41), 0.03, 0.08, facecolor="#FEE2E2", edgecolor="#DC2626", lw=1.0))
    ax.text(0.48, 0.45, "48h", ha="center", va="center", fontsize=6.8, fontweight="bold", color="#991B1B")
    ax.add_patch(mpatches.Rectangle((0.50, 0.41), 0.21, 0.08, facecolor="#DCFCE7", edgecolor="#16A34A", lw=1.0))
    ax.text(0.605, 0.45, "VAL: 8,712h | 2024-09 -> 2025-08", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#14532D")
    ax.add_patch(mpatches.Rectangle((0.715, 0.41), 0.03, 0.08, facecolor="#FEE2E2", edgecolor="#DC2626", lw=1.0))
    ax.text(0.73, 0.45, "48h", ha="center", va="center", fontsize=6.8, fontweight="bold", color="#991B1B")
    ax.add_patch(mpatches.Rectangle((0.75, 0.41), 0.23, 0.08, facecolor="#FEF3C7", edgecolor="#D97706", lw=1.0))
    ax.text(0.865, 0.45, "TEST: 11,443h | 2025-09 -> 2026-12", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#78350F")

    # 4 synchronized dataset exports at bottom
    exports = [
        (0.02, 0.05, 0.215, 0.25, "tab_raw_*.parquet", "170 cols (unscaled)\nUsed by GBDT (LightGBM,\nXGBoost) & Linear v1", "#F8FAFC", "#475569"),
        (0.265, 0.05, 0.215, 0.25, "tab_scaled_*.parquet", "170 cols (train-standardized)\nUsed by Ridge v2-v4,\nFourierRidge & ProphetExog", "#F8FAFC", "#475569"),
        (0.51, 0.05, 0.215, 0.25, "series_*.parquet", "35 cols (20 core + Fourier)\nUsed by Fourier OLS v1 &\nProphet v1 statistical models", "#F8FAFC", "#475569"),
        (0.755, 0.05, 0.225, 0.25, "seq_*.npz (72h Windows)", "(N, 72, 154) gap-free tensors\nUsed by 7 PyTorch sequence\narchitectures & DeepEnsembles", "#F8FAFC", "#475569"),
    ]
    for x, y, w, h, t, s, fc, ec in exports:
        _draw_box(ax, x, y, w, h, t, s, fc, ec, title_size=8.3, sub_size=7.0)
        _arrow(ax, x + w / 2, 0.41, x + w / 2, 0.305, "#64748B", lw=1.0)

    plt.tight_layout(pad=0.2)
    fig.savefig(OUT_DIR / "fig2_data_preprocess_pipeline.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig2_data_preprocess_pipeline.png", bbox_inches="tight")
    plt.close(fig)


def make_fig3_family_progression() -> None:
    with open("/home/death_note/Projects/AgentWeather/models/hybrid/leaderboard.json") as f:
        lb = {r["model"]: r for r in json.load(f)}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Left: Bar chart of family progression + excluded candidates
    entries = [
        ("60-ep GRU (excluded)", 13.50, "#94A3B8", True, "overfit ep 3-15"),
        ("Baseline: linear_v4", 13.99, "#64748B", False, "29 KB | <5s"),
        ("Statistical: fourier_ridge_v2", 16.00, "#2563EB", False, "19 KB | <5s"),
        ("Deep: deep_ensemble_v6 (7 nets)", 16.03, "#7C3AED", False, "6.9 MB | GPU"),
        ("GBDT: gbdt_blend_v1", 16.61, "#D97706", False, "10.3 MB | <30s"),
        ("Hybrid (CPU): hybrid_cpu5", 18.22, "#0D9488", False, "4.9 KB | PyTorch-free"),
        ("Greedy K=8 (excluded)", 18.56, "#94A3B8", True, "2x runtime"),
        ("Hybrid (Champ): hybrid_k4", 18.58, "#16A34A", False, "4.8 KB | Val +18.74%"),
        ("Hybrid (Alt): hybrid_top6", 18.61, "#15803D", False, "5.0 KB | Val +18.44%"),
        ("All-18 Hybrid (excluded)", 18.67, "#94A3B8", True, "3x runtime (+0.09pp)"),
    ]
    y_pos = np.arange(len(entries))
    vals = [e[1] for e in entries]
    colors = [e[2] for e in entries]
    bars = ax1.barh(y_pos, vals, color=colors, edgecolor="#1E293B", linewidth=0.6, height=0.68)
    for bar, (_, val, _, hatched, note) in zip(bars, entries):
        if hatched:
            bar.set_hatch("///")
            bar.set_alpha(0.7)
        ax1.text(val + 0.15, bar.get_y() + bar.get_height() / 2, f"+{val:.2f}% ({note})", va="center", ha="left", fontsize=7.3, color="#0F172A")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([e[0] for e in entries], fontsize=8.0)
    ax1.set_xlim(0, 29.8)
    ax1.set_xlabel("Mean Test RMSE Reduction vs. 24h Persistence (%)")
    ax1.set_title("(a) Family Champions & Excluded Candidates")
    ax1.grid(axis="x", linestyle="--", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: Per-target RMSE gain (%) heatmap across 5 family champions
    models = [
        ("linear_v4_tab_scaled", "Baseline\n(Linear v4)"),
        ("fourier_ridge_v2_tab_scaled", "Statistical\n(FourierRidge)"),
        ("deep_ensemble_v6_seq", "Deep 72h\n(DeepEns v6)"),
        ("gbdt_blend_v1_tab_raw", "GBDT\n(Blend v1)"),
        ("hybrid_k4_v1_hybrid", "Hybrid K=4\n(Champion)"),
    ]
    targets = [
        ("y_aqi_rmse", "AQI"),
        ("y_temp_rmse", "Temp"),
        ("y_humidity_rmse", "Humidity"),
        ("y_uv_index_rmse", "UV Index"),
        ("y_wind_speed_rmse", "Wind Spd"),
        ("y_wind_u_rmse", "Wind U"),
        ("y_wind_v_rmse", "Wind V"),
        ("y_raining_rmse", "Rain Prob"),
        ("y_rain_wet_mm_rmse", "Rain Wet"),
    ]
    base = lb["persistence_24h"]
    mat = np.zeros((len(targets), len(models)))
    for i, (tk, _) in enumerate(targets):
        bval = float(base[tk])
        for j, (mk, _) in enumerate(models):
            mval = float(lb[mk][tk])
            mat[i, j] = 100.0 * (bval - mval) / bval

    im = ax2.imshow(mat, cmap="YlGn", aspect="auto", vmin=5, vmax=27)
    ax2.set_xticks(np.arange(len(models)))
    ax2.set_xticklabels([m[1] for m in models], fontsize=7.8)
    ax2.set_yticks(np.arange(len(targets)))
    ax2.set_yticklabels([t[1] for t in targets], fontsize=8.2)
    ax2.set_title("(b) Per-KPI Test RMSE Gain (%) — Error Orthogonality")

    for i in range(len(targets)):
        row_max = mat[i].max()
        for j in range(len(models)):
            v = mat[i, j]
            is_best = abs(v - row_max) < 0.05
            ax2.text(
                j,
                i,
                f"+{v:.1f}%",
                ha="center",
                va="center",
                fontsize=7.6,
                fontweight="bold" if is_best else "normal",
                color="white" if v > 19.5 else "#0F172A",
            )
    cbar = fig.colorbar(im, ax=ax2, fraction=0.042, pad=0.03)
    cbar.set_label("RMSE Reduction (%)", fontsize=8.0)

    plt.tight_layout(pad=0.6)
    fig.savefig(OUT_DIR / "fig3_family_progression.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig3_family_progression.png", bbox_inches="tight")
    plt.close(fig)


def make_fig4_hybrid_elbow_weights() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.2), gridspec_kw={"width_ratios": [1.0, 1.15]})

    # Left: Exact Greedy Forward Selection curve from hybrid_p1.ipynb
    ks = np.arange(1, 9)
    val_gains = [16.14, 17.56, 18.53, 18.74, 18.88, 18.93, 18.99, 19.03]
    test_gains = [16.04, 17.92, 18.28, 18.58, 18.56, 18.50, 18.48, 18.56]
    added = ["DeepEns v6", "+XGBoost", "+Linear v2", "+FourierOLS", "+DeepEns v5", "+DLinear", "+Linear v1", "+ResBiGRU"]

    ax1.plot(ks, val_gains, "o-", color="#2563EB", lw=2.0, markersize=6, label="Validation Gain (%)")
    ax1.plot(ks, test_gains, "s-", color="#16A34A", lw=2.2, markersize=6, label="Test Gain (%)")
    ax1.axhline(19.11, color="#2563EB", ls="--", lw=1.0, alpha=0.6, label="All-18 Val (+19.11%)")
    ax1.axhline(18.67, color="#16A34A", ls=":", lw=1.2, alpha=0.75, label="All-18 Test (+18.67%)")
    ax1.axvline(4, color="#DC2626", ls="--", lw=1.1, alpha=0.7)
    ax1.annotate(
        "K=4 Elbow\nTest +18.58%\n(within 0.09pp of All-18)",
        xy=(4, 18.58),
        xytext=(4.6, 16.75),
        fontsize=7.8,
        fontweight="bold",
        color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2", ec="#DC2626", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.1),
    )

    ax1.set_xticks(ks)
    ax1.set_xticklabels([f"K={k}\n{lbl}" for k, lbl in zip(ks, added)], fontsize=6.8, rotation=22, ha="right")
    ax1.set_ylim(15.6, 19.5)
    ax1.set_ylabel("Mean RMSE Gain vs. Persistence (%)")
    ax1.set_title("(a) Greedy Forward Selection Elbow (18 Candidates)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=7.4, frameon=True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: Exact SLSQP convex weight matrix for hybrid_k4_v1_hybrid
    targets = ["y_aqi", "y_temp", "y_humidity", "y_uv_index", "y_wind_speed", "y_wind_u", "y_wind_v", "y_raining", "y_rain_wet_mm"]
    members = ["Linear v2\n(Baseline)", "FourierOLS v1\n(Statistical)", "DeepEns v6\n(72h Deep)", "XGBoost v1\n(GBDT)"]
    weights = np.array(
        [
            [1.00, 0.00, 0.00, 0.00],  # y_aqi
            [0.02, 0.04, 0.49, 0.45],  # y_temp
            [0.28, 0.00, 0.19, 0.53],  # y_humidity
            [0.46, 0.10, 0.00, 0.44],  # y_uv_index
            [0.00, 0.00, 0.27, 0.73],  # y_wind_speed
            [0.24, 0.52, 0.12, 0.11],  # y_wind_u
            [0.33, 0.00, 0.13, 0.54],  # y_wind_v
            [0.05, 0.07, 0.42, 0.46],  # y_raining
            [0.00, 0.81, 0.19, 0.00],  # y_rain_wet_mm
        ]
    )

    im = ax2.imshow(weights, cmap="Blues", aspect="auto", vmin=0, vmax=1.0)
    ax2.set_xticks(np.arange(len(members)))
    ax2.set_xticklabels(members, fontsize=8.0)
    ax2.set_yticks(np.arange(len(targets)))
    ax2.set_yticklabels(targets, fontsize=8.2)
    ax2.set_title("(b) Exact Val-Fitted SLSQP Weights (hybrid_k4_v1_hybrid)")
    for i in range(weights.shape[0]):
        for j in range(weights.shape[1]):
            w = weights[i, j]
            ax2.text(
                j,
                i,
                f"{w:.2f}" if w > 0.005 else "—",
                ha="center",
                va="center",
                fontsize=8.0,
                fontweight="bold" if w >= 0.40 else "normal",
                color="white" if w > 0.55 else "#0F172A",
            )
    cbar = fig.colorbar(im, ax=ax2, fraction=0.045, pad=0.03)
    cbar.set_label("Convex Weight (sum = 1)", fontsize=8.0)

    plt.tight_layout(pad=0.6)
    fig.savefig(OUT_DIR / "fig4_hybrid_elbow_weights.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig4_hybrid_elbow_weights.png", bbox_inches="tight")
    plt.close(fig)


def make_fig5_agent_decisions() -> None:
    fig, ax = plt.subplots(figsize=(11.4, 5.7))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.axis("off")

    # Top main LangGraph spine
    _draw_box(ax, 0.03, 0.77, 0.12, 0.16, "START", "Trigger:\nhourly | daily\n+ pull ledger", "#F1F5F9", "#334155")
    _draw_box(ax, 0.18, 0.77, 0.18, 0.16, "1. Forecast Node", "Load val-champion\nPredict 24h curve\nCache 5 families (60 KB)", "#EFF6FF", "#2563EB")
    _draw_box(ax, 0.39, 0.77, 0.18, 0.16, "2. Alert Node", "Check 6 hazard rules\n(AQI, Temp, Hum,\nUV, Wind, Rain)", "#FEF3C7", "#D97706")
    _draw_box(ax, 0.60, 0.77, 0.18, 0.16, "3. Drift Node", "Same-season Data PSI\nMatured Model RMSE\nAdaptive Retrain Gate", "#FCE7F3", "#BE185D")
    _draw_box(ax, 0.82, 0.77, 0.16, 0.16, "4. Report Node", "2-stage rain hurdle\n2x3 chart + README\nSync GitHub (daily)", "#DCFCE7", "#15803D")

    _arrow(ax, 0.15, 0.85, 0.18, 0.85, "#334155")
    _arrow(ax, 0.36, 0.85, 0.39, 0.85, "#2563EB")
    _arrow(ax, 0.57, 0.85, 0.60, 0.85, "#D97706")
    _arrow(ax, 0.78, 0.85, 0.82, 0.85, "#15803D")
    ax.text(0.80, 0.985, "Conditional Edge: trigger == 'daily' OR has_new_alerts", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#15803D")

    # Quiet hourly skip
    _draw_box(ax, 0.83, 0.52, 0.15, 0.12, "END (Quiet Hourly)", "Skip report/commit\nPush ledger if --push", "#F1F5F9", "#64748B", title_size=7.8, sub_size=6.8)
    ax.plot([0.76, 0.905], [0.77, 0.71], color="#64748B", lw=1.1, ls="--", zorder=5)
    _arrow(ax, 0.905, 0.71, 0.905, 0.645, "#64748B", lw=1.1, ls="--")
    ax.text(0.885, 0.725, "No alert &\nhourly", fontsize=6.8, color="#475569", ha="center")

    # Alert decision sub-panel (left-middle)
    _draw_box(
        ax,
        0.04,
        0.34,
        0.33,
        0.34,
        "Alert Decision & 3-Audience Routing (Deterministic)",
        "Thresholds (EMERGENCY / WARNING / ADVISORY):\n"
        "• AQI >= 301 / 201 / 151   • Temp >= 45 / 40 °C\n"
        "• UV >= 11 / 8                  • Humidity >= 85%\n"
        "• Wind >= 14.0 / 10.8 m/s  • Rain >= 7.6 / 2.5 mm\n\n"
        "If >= 1 rule fires -> set has_new_alerts=True,\n"
        "emit guidance for General Public, Sensitive Groups,\n"
        "and Outdoor Workers -> log to alerts.jsonl",
        "#FFFBEB",
        "#D97706",
        title_size=8.1,
        sub_size=6.9,
    )
    _arrow(ax, 0.45, 0.77, 0.25, 0.685, "#D97706", ls=":")

    # Drift & Two-Tier Adaptive Retraining decision tree (middle-right)
    _draw_box(
        ax,
        0.39,
        0.47,
        0.19,
        0.21,
        "Data Drift Check",
        "Last 168h vs same-month\nhistorical reference\nPSI >= 0.20 (7 cols)\n-> Log & alert_team",
        "#FDF2F8",
        "#BE185D",
        title_size=8.0,
        sub_size=6.9,
    )
    _draw_box(
        ax,
        0.60,
        0.47,
        0.20,
        0.21,
        "Model Drift Check",
        "Matured forecasts vs actuals\nRMSE_live / RMSE_val >= 1.35\n-> drift_severity:\nHIGH (>=2 metrics or >=1.6x)",
        "#FDF2F8",
        "#BE185D",
        title_size=8.0,
        sub_size=6.9,
    )
    _arrow(ax, 0.65, 0.77, 0.485, 0.685, "#BE185D")
    _arrow(ax, 0.70, 0.77, 0.70, 0.685, "#BE185D")

    # Retraining execution box
    _draw_box(
        ax,
        0.39,
        0.04,
        0.59,
        0.34,
        "Two-Tier CPU-Safe Adaptive Retraining (if retrain_on_drift & model_drift)",
        "1. Always retrain fast tabular families (<2.5 min, <400 MB RAM): baseline, statistical, gbdt\n"
        "2. Deep gate (ATMOS_RETRAIN_DEEP): =0 on 2-vCPU HF Spaces -> freeze deep_ensemble_v6 (<100 ms CPU infer)\n"
        "3. Severity-aware Hybrid SLSQP re-fit (<1 s):\n"
        "     • Moderate drift -> re-fit hybrid_k4_v1_hybrid (4-family blend with frozen deep)\n"
        "     • High drift (>=2 metrics or ratio >=1.6) -> re-fit BOTH hybrid_k4 AND PyTorch-free hybrid_cpu5\n"
        "     • No PyTorch installed -> re-fit hybrid_cpu5_v1_hybrid only\n"
        "4. Promotion Gate: select strategy='hybrid' vs 'single_model' strictly by highest validation RMSE gain",
        "#F0FDF4",
        "#15803D",
        title_size=8.2,
        sub_size=7.0,
    )
    _arrow(ax, 0.70, 0.47, 0.70, 0.385, "#15803D")

    # Ledger box at bottom-left, connected cleanly via left gutter (x=0.015)
    _draw_box(
        ax,
        0.04,
        0.04,
        0.33,
        0.23,
        "JSONL Forecast Ledger (dataset/ledger/)",
        "• forecasts.jsonl (24h trajectories for maturity audit)\n"
        "• alerts.jsonl (tiered hazards + 3-audience payloads)\n"
        "• drift.jsonl (data PSI & model RMSE ratio events)\n"
        "• reports.jsonl (daily/alert briefing archive)\n"
        "Synced bidirectionally with Hopsworks Feature Store",
        "#F8FAFC",
        "#475569",
        title_size=8.0,
        sub_size=6.9,
    )
    ax.plot([0.21, 0.21, 0.015, 0.015], [0.77, 0.725, 0.725, 0.155], color="#475569", lw=1.1, ls=":", zorder=5)
    _arrow(ax, 0.015, 0.155, 0.04, 0.155, "#475569", lw=1.1, ls=":")
    _arrow(ax, 0.205, 0.34, 0.205, 0.275, "#D97706", lw=1.0, ls=":")

    plt.tight_layout(pad=0.2)
    fig.savefig(OUT_DIR / "fig5_agent_decision_architecture.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig5_agent_decision_architecture.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_architecture()
    make_fig2_preprocess_pipeline()
    make_fig3_family_progression()
    make_fig4_hybrid_elbow_weights()
    make_fig5_agent_decisions()
    print("Generated 5 publication figures in", OUT_DIR)
