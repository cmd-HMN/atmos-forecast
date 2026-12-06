from __future__ import annotations

import json
import math
import pickle
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, TimeSeriesSplit, cross_validate

from common.eta import ETATracker

Variant = Literal["tab_raw", "tab_scaled", "series", "seq", "all"]
FillStrategy = Literal["zero", "mean", "median", "ffill"]
SINGLE_VARIANTS: tuple[str, ...] = ("tab_raw", "tab_scaled", "series", "seq")

BINARY_TARGETS: list[str] = ["y_raining"]
FLOAT_LEVEL_TARGETS: list[str] = [
    "y_aqi",
    "y_temp",
    "y_humidity",
    "y_uv_index",
    "y_wind_speed",
    "y_wind_u",
    "y_wind_v",
]
FLOAT_DELTA_TARGETS: list[str] = [
    "yd_aqi",
    "yd_temp",
    "yd_humidity",
    "yd_uv_index",
    "yd_wind_speed",
]
FLOAT_WET_ONLY_TARGETS: list[str] = ["y_rain_wet"]
ALL_REG_TARGETS: list[str] = FLOAT_LEVEL_TARGETS + FLOAT_DELTA_TARGETS

DELTA_TO_BASE: dict[str, tuple[str, str]] = {
    "y_aqi": ("yd_aqi", "aqi"),
    "y_temp": ("yd_temp", "temp"),
    "y_humidity": ("yd_humidity", "humidity"),
    "y_uv_index": ("yd_uv_index", "uv_index"),
    "y_wind_speed": ("yd_wind_speed", "wind_speed"),
}

PHYSICAL_CLIPS: dict[str, tuple[float, float]] = {
    "y_aqi": (0.0, 500.0),
    "y_temp": (-90.0, 60.0),
    "y_humidity": (0.0, 100.0),
    "y_uv_index": (0.0, 15.0),
    "y_wind_speed": (0.0, 120.0),
}


def find_project_root(start: Path | None = None) -> Path:
    base = (start or Path.cwd()).resolve()
    for parent in (base, *base.parents):
        if (parent / "pyproject.toml").is_file() or (parent / "config.yaml").is_file():
            return parent
    raise FileNotFoundError(f"Could not locate project root above {base}")


def flatten_dict(
    d: dict[str, Any], parent_key: str = "", sep: str = "_"
) -> dict[str, Any]:
    items: dict[str, Any] = {}
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else str(k)
        if isinstance(v, dict):
            items.update(flatten_dict(v, new_key, sep=sep))
        else:
            items[new_key] = v
    return items


def read_json(path: str | Path) -> Any:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"JSON file not found: {file_path}")
    with file_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def get_json_paths(
    root_dir: str | Path | None = None,
    default_subpath: str | Path = Path("dataset") / "processed",
) -> list[Path]:
    root = Path(root_dir).resolve() if root_dir is not None else find_project_root()
    folder = root / default_subpath
    if not folder.is_dir():
        return []
    valid_paths: list[Path] = []
    for file_path in sorted(folder.rglob("*.json")):
        try:
            read_json(file_path)
            valid_paths.append(file_path)
        except (json.JSONDecodeError, OSError):
            continue
    return valid_paths


def resolve_processed_dir(
    processed_dir: str | Path | None = None,
    download: bool = False,
) -> Path:
    root = find_project_root()
    base = (
        Path(processed_dir).resolve()
        if processed_dir is not None
        else (root / "dataset" / "processed")
    )
    if download or not (base / "splits").is_dir():
        from data.storage.hopsworks import pull_dataset

        pull_dataset(subdirs=["processed"], local_dir=root / "dataset")
    return base


def get_manifest_cols(base: Path) -> tuple[list[str], list[str]]:
    manifest = read_json(base / "manifest.json")
    return list(manifest["feature_cols"]), list(manifest["target_cols"])


def read_split_variant(base: Path, variant: str, split: str) -> Any:
    sdir = base / "splits" / split
    if variant == "seq":
        return dict(np.load(sdir / f"seq_{split}.npz", allow_pickle=True))
    return pl.read_parquet(sdir / f"{variant}_{split}.parquet")


def load_dataset(
    variant: Variant = "tab_raw",
    download: bool = False,
    processed_dir: str | Path | None = None,
) -> tuple[Any, Any, Any, list[str], list[str]]:
    base = resolve_processed_dir(processed_dir=processed_dir, download=download)
    feature_cols, target_cols = get_manifest_cols(base)
    if variant == "all":
        train = {v: read_split_variant(base, v, "train") for v in SINGLE_VARIANTS}
        val = {v: read_split_variant(base, v, "val") for v in SINGLE_VARIANTS}
        test = {v: read_split_variant(base, v, "test") for v in SINGLE_VARIANTS}
        return train, val, test, feature_cols, target_cols
    train = read_split_variant(base, variant, "train")
    val = read_split_variant(base, variant, "val")
    test = read_split_variant(base, variant, "test")
    return train, val, test, feature_cols, target_cols


def check_nulls(df: pl.DataFrame) -> pl.DataFrame:
    counts = {c: df[c].null_count() for c in df.columns if df[c].null_count() > 0}
    if not counts:
        return pl.DataFrame({"column": [], "nulls": [], "pct": []})
    total = max(df.height, 1)
    return pl.DataFrame(
        {
            "column": list(counts.keys()),
            "nulls": list(counts.values()),
            "pct": [round(100.0 * n / total, 2) for n in counts.values()],
        }
    ).sort("nulls", descending=True)


def fit_fill_values(
    train_df: pl.DataFrame,
    cols: list[str],
    strategy: FillStrategy = "zero",
) -> dict[str, float]:
    values: dict[str, float] = {}
    for col in cols:
        if col not in train_df.columns or not train_df.schema[col].is_numeric():
            continue
        if strategy == "zero":
            values[col] = 0.0
        elif strategy == "mean":
            val = train_df[col].drop_nulls().mean()
            values[col] = float(val) if isinstance(val, (int, float)) else 0.0
        elif strategy == "median":
            val = train_df[col].drop_nulls().median()
            values[col] = float(val) if isinstance(val, (int, float)) else 0.0
    return values


def fill_nulls(
    df: pl.DataFrame,
    strategy: FillStrategy = "zero",
    cols: list[str] | None = None,
    exclude: tuple[str, ...] = ("time", "y_rain_wet"),
    fill_values: dict[str, float] | None = None,
    ffill_limit: int = 3,
) -> pl.DataFrame:
    target_cols = [
        c
        for c in (cols or df.columns)
        if c in df.columns and c not in exclude and df.schema[c].is_numeric()
    ]
    if strategy == "ffill":
        return df.with_columns(
            [pl.col(c).forward_fill(limit=ffill_limit) for c in target_cols]
        )
    vals = (
        fill_values
        if fill_values is not None
        else fit_fill_values(df, target_cols, strategy=strategy)
    )
    return df.with_columns(
        [pl.col(c).fill_null(vals[c]) for c in target_cols if c in vals]
    )


def get_baseline(
    root_dir: str | Path | None = None,
    default_subpath: str | Path = Path("dataset") / "processed",
) -> pl.DataFrame:
    for path in get_json_paths(root_dir=root_dir, default_subpath=default_subpath):
        if "baseline" in path.name.lower():
            data = read_json(path)
            if isinstance(data, dict) and any(
                isinstance(v, dict) for v in data.values()
            ):
                rows = [
                    {"name": k, **flatten_dict(v)}
                    if isinstance(v, dict)
                    else {"name": k, "value": v}
                    for k, v in data.items()
                ]
                return pl.DataFrame(rows)
            if isinstance(data, dict):
                return pl.DataFrame([data])
    return pl.DataFrame()


def plot_baseline(
    df: pl.DataFrame,
    ncols: int = 3,
    figsize_per_plot: tuple[float, float] = (4.5, 3.0),
) -> None:
    if df.is_empty():
        return
    num_cols = [c for c, t in df.schema.items() if t.is_numeric()]
    labels = (
        df["name"].to_list()
        if "name" in df.columns
        else [str(i) for i in range(df.height)]
    )
    n = len(num_cols)
    ncols = min(ncols, max(n, 1))
    nrows = math.ceil(n / ncols)
    _fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(figsize_per_plot[0] * ncols, figsize_per_plot[1] * nrows),
        squeeze=False,
    )
    for ax, col in zip(axes.ravel(), num_cols):
        vals = df[col].fill_null(0.0).to_list()
        bars = ax.bar(
            labels, vals, color=["#1b3b5c", "#1b9e77", "#d95f02"][: len(labels)]
        )
        ax.bar_label(bars, fmt="%.2f", fontsize=7.5, padding=2)
        ax.set_title(col, fontsize=9.5, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(y=0.18)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    plt.tight_layout()
    plt.show()


def _align_metric_frames(
    baseline_df: pl.DataFrame,
    model_df: pl.DataFrame,
) -> tuple[pl.DataFrame, list[str]]:
    base_num = {c for c, t in baseline_df.schema.items() if t.is_numeric()}
    mod_num = {c for c, t in model_df.schema.items() if t.is_numeric()}
    shared = [c for c in baseline_df.columns if c in (base_num & mod_num)]
    joined = baseline_df.select(["name", *shared]).join(
        model_df.select(["name", *shared]),
        on="name",
        how="inner",
        suffix="_model",
    )
    return joined, shared


def _build_comparison_table(
    joined: pl.DataFrame,
    metric_cols: list[str],
) -> pl.DataFrame:
    rows: list[dict[str, Any]] = []
    for row in joined.iter_rows(named=True):
        split_name = str(row["name"])
        for col in metric_cols:
            b_val = float(row[col])
            m_val = float(row[f"{col}_model"])
            delta = m_val - b_val
            pct = (100.0 * delta / abs(b_val)) if abs(b_val) > 1e-12 else 0.0
            higher_better = col.endswith("_r2")
            improved = (m_val > b_val) if higher_better else (m_val < b_val)
            rows.append(
                {
                    "split": split_name,
                    "metric": col,
                    "baseline": round(b_val, 4),
                    "model": round(m_val, 4),
                    "delta": round(delta, 4),
                    "pct_change": round(pct, 2),
                    "improved": improved,
                }
            )
    return pl.DataFrame(rows)


def compare_baseline(
    model_df: pl.DataFrame,
    baseline_df: pl.DataFrame | None = None,
    baseline_name: str = "baseline",
    model_name: str = "model",
    show_plot: bool = True,
    ncols: int = 3,
) -> pl.DataFrame:
    base = baseline_df if baseline_df is not None else get_baseline()
    if base.is_empty() or model_df.is_empty():
        return pl.DataFrame()
    joined, metric_cols = _align_metric_frames(base, model_df)
    comparison_df = _build_comparison_table(joined, metric_cols)
    if show_plot and metric_cols:
        splits = joined["name"].to_list()
        n = len(metric_cols)
        ncols = min(ncols, n)
        nrows = math.ceil(n / ncols)
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(4.6 * ncols, 3.0 * nrows), squeeze=False
        )
        for ax, col in zip(axes.ravel(), metric_cols):
            x = np.arange(len(splits))
            width = 0.36
            b_vals = joined[col].fill_null(0.0).to_list()
            m_vals = joined[f"{col}_model"].fill_null(0.0).to_list()
            b1 = ax.bar(
                x - width / 2, b_vals, width=width, label=baseline_name, color="#1b3b5c"
            )
            b2 = ax.bar(
                x + width / 2, m_vals, width=width, label=model_name, color="#1b9e77"
            )
            ax.bar_label(b1, fmt="%.2f", fontsize=7.5, padding=2)
            ax.bar_label(b2, fmt="%.2f", fontsize=7.5, padding=2)
            ax.axhline(0, color="gray", linewidth=0.8, alpha=0.6)
            ax.set_title(col, fontsize=9.5, fontweight="bold")
            ax.set_xticks(x)
            ax.set_xticklabels(splits, fontsize=8.5)
            ax.spines[["top", "right"]].set_visible(False)
            ax.margins(y=0.18)
        for ax in axes.ravel()[n:]:
            ax.set_visible(False)
        handles, lbls = axes.ravel()[0].get_legend_handles_labels()
        fig.legend(
            handles, lbls, loc="upper center", ncol=2, frameon=False, fontsize=10
        )
        plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.98))
        plt.show()
    return comparison_df


def clip_target_preds(col: str, y_pred: np.ndarray) -> np.ndarray:
    if col in PHYSICAL_CLIPS:
        lo, hi = PHYSICAL_CLIPS[col]
        return np.clip(y_pred, lo, hi)
    return y_pred


def regression_row(
    y_true: np.ndarray, y_pred: np.ndarray, prefix: str
) -> dict[str, float]:
    return {
        f"{prefix}_rmse": round(float(root_mean_squared_error(y_true, y_pred)), 4),
        f"{prefix}_mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        f"{prefix}_r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def make_cv(
    n_splits: int = 5,
    gap: int = 48,
    time_series: bool = False,
    shuffle: bool = False,
) -> TimeSeriesSplit | KFold:
    if time_series:
        return TimeSeriesSplit(n_splits=n_splits, gap=gap)
    return KFold(n_splits=n_splits, shuffle=shuffle)


def score_cv_target(
    estimator: Any,
    X: np.ndarray,
    y: np.ndarray,
    cv: TimeSeriesSplit | KFold,
) -> dict[str, float]:
    res = cross_validate(
        clone(estimator),
        X,
        y,
        cv=cv,
        scoring={
            "rmse": "neg_root_mean_squared_error",
            "mae": "neg_mean_absolute_error",
            "r2": "r2",
        },
        n_jobs=-1,
    )
    return {
        "cv_rmse_mean": round(float(-np.mean(res["test_rmse"])), 4),
        "cv_rmse_std": round(float(np.std(res["test_rmse"])), 4),
        "cv_mae_mean": round(float(-np.mean(res["test_mae"])), 4),
        "cv_r2_mean": round(float(np.mean(res["test_r2"])), 4),
    }


def run_cv_and_fit(
    X_train: pl.DataFrame,
    y_train: pl.DataFrame,
    estimator: Any = None,
    n_splits: int = 5,
    time_series: bool = False,
    gap: int = 48,
    sample_weight: np.ndarray | None = None,
    weight_targets_containing: str | None = None,
    use_rich: bool = False,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    base_model = estimator if estimator is not None else LinearRegression()
    cv = make_cv(n_splits=n_splits, gap=gap, time_series=time_series)
    X = X_train.to_numpy()
    targets = y_train.columns
    rows: list[dict[str, Any]] = []
    fitted: dict[str, Any] = {}
    eta = ETATracker(total_steps=len(targets), use_rich=use_rich)
    with eta:
        for col in targets:
            with eta.step(f"CV + Fit ({n_splits} folds): {col}"):
                y = y_train[col].to_numpy()
                scores = score_cv_target(base_model, X, y, cv)
                rows.append({"target": col, **scores})
                model: Any = clone(base_model)
                use_w = sample_weight is not None and (
                    weight_targets_containing is None
                    or weight_targets_containing in col
                )
                if use_w:
                    model.fit(X, y, sample_weight=sample_weight)
                else:
                    model.fit(X, y)
                fitted[col] = model
    return pl.DataFrame(rows), fitted


def tune_rain_threshold(
    clf_model: Any,
    X_val_df: pl.DataFrame,
    y_val_df: pl.DataFrame,
) -> float:
    probs = clf_model.predict_proba(X_val_df.to_numpy())[:, 1]
    y_true = y_val_df["y_raining"].to_numpy()
    best_thr, best_f1 = 0.5, -1.0
    for thr in np.linspace(0.10, 0.90, 81):
        score = float(
            f1_score(y_true, (probs >= thr).astype(int), zero_division=cast(Any, 0))
        )
        if score > best_f1:
            best_f1, best_thr = score, float(thr)
    return round(best_thr, 3)


def evaluate_rain_classifier(
    clf_model: Any,
    splits: dict[str, tuple[pl.DataFrame, pl.DataFrame]],
    threshold: float = 0.5,
) -> pl.DataFrame:
    rows: list[dict[str, Any]] = []
    for split_name, (X_df, y_df) in splits.items():
        y_true = y_df["y_raining"].to_numpy()
        probs = clf_model.predict_proba(X_df.to_numpy())[:, 1]
        preds = (probs >= threshold).astype(int)
        rows.append(
            {
                "split": split_name,
                "threshold": threshold,
                "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
                "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
                "f1": round(
                    float(f1_score(y_true, preds, zero_division=cast(Any, 0))), 4
                ),
                "brier": round(float(brier_score_loss(y_true, probs)), 4),
                "pred_wet_pct": round(100.0 * float(np.mean(preds)), 2),
                "true_wet_pct": round(100.0 * float(np.mean(y_true)), 2),
            }
        )
    return pl.DataFrame(rows)


def evaluate_models(
    models: dict[str, Any],
    splits: dict[str, tuple[pl.DataFrame, pl.DataFrame]],
    clip_bounds: bool = True,
    rain_threshold: float | None = None,
    use_delta_reconstruction: bool = False,
    raw_splits_for_delta: dict[str, pl.DataFrame] | None = None,
) -> pl.DataFrame:
    rows: list[dict[str, Any]] = []
    for split_name, (X_df, y_df) in splits.items():
        X = X_df.to_numpy()
        row: dict[str, Any] = {"name": split_name}
        if use_delta_reconstruction and raw_splits_for_delta is not None:
            raw_df = raw_splits_for_delta[split_name]
            for level_col, (delta_col, base_col) in DELTA_TO_BASE.items():
                if delta_col in models:
                    y_true = y_df[level_col].to_numpy()
                    y_hat = raw_df[base_col].to_numpy() + models[delta_col].predict(X)
                    if clip_bounds:
                        y_hat = clip_target_preds(level_col, y_hat)
                    row.update(regression_row(y_true, y_hat, level_col))
        for col, model in models.items():
            if use_delta_reconstruction and col in DELTA_TO_BASE:
                continue
            if col == "y_rain_wet":
                mask = y_df["y_raining"] == 1
                X_wet = X_df.filter(mask).to_numpy()
                y_true = np.expm1(y_df.filter(mask)["y_rain_wet"].to_numpy())
                y_pred = np.clip(np.expm1(model.predict(X_wet)), 0.0, 500.0)
                row.update(regression_row(y_true, y_pred, "y_rain_wet_mm"))
            elif col == "y_raining" and rain_threshold is not None:
                y_true = y_df[col].to_numpy()
                probs = model.predict_proba(X)[:, 1]
                y_pred = (probs >= rain_threshold).astype(int)
                row.update(regression_row(y_true, y_pred, col))
            else:
                y_true = y_df[col].to_numpy()
                y_pred = model.predict(X)
                if clip_bounds:
                    y_pred = clip_target_preds(col, y_pred)
                row.update(regression_row(y_true, y_pred, col))
        rows.append(row)
    return pl.DataFrame(rows)


def save_model_bundle(
    filename: str,
    models: dict[str, Any],
    feature_cols: list[str],
    dataset_variant: str,
    version: str,
    rain_threshold: float | None = None,
    clip_bounds: bool = True,
    use_delta_reconstruction: bool = False,
    metrics_df: pl.DataFrame | None = None,
    notes: str = "",
    artifacts_dir: Path | None = None,
) -> Path:
    root = find_project_root()
    out_dir = artifacts_dir or (root / "model" / "artifacts")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / (filename if filename.endswith(".pkl") else f"{filename}.pkl")
    bundle: dict[str, Any] = {
        "version": version,
        "dataset_variant": dataset_variant,
        "saved_at_utc": datetime.now(UTC).isoformat(),
        "feature_cols": list(feature_cols),
        "target_names": list(models.keys()),
        "rain_threshold": rain_threshold,
        "clip_bounds": clip_bounds,
        "use_delta_reconstruction": use_delta_reconstruction,
        "notes": notes,
        "metrics": metrics_df.to_dicts() if metrics_df is not None else [],
        "models": models,
    }
    with out_path.open("wb") as handle:
        pickle.dump(bundle, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return out_path


def load_model_bundle(
    filename: str,
    artifacts_dir: Path | None = None,
) -> dict[str, Any]:
    root = find_project_root()
    base_dir = artifacts_dir or (root / "model" / "artifacts")
    path = Path(filename)
    if not path.is_file():
        path = base_dir / (filename if filename.endswith(".pkl") else f"{filename}.pkl")
    if not path.is_file():
        raise FileNotFoundError(f"Model bundle not found: {path}")
    with path.open("rb") as handle:
        return pickle.load(handle)
