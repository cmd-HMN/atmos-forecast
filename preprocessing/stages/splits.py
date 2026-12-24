import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import polars as pl

from common.exceptions import DataMissingError, ParityError, SchemaMismatchError
from preprocessing.stages.features_lag import TARGET_COLS, build_features

SEQ_TARGET_COLS: list[str] = [
    "y_aqi",
    "y_temp",
    "y_humidity",
    "y_uv_index",
    "y_wind_speed",
    "y_wind_u",
    "y_wind_v",
]
BASELINE_PAIRS: list[tuple[str, str]] = [
    ("y_aqi", "aqi"),
    ("y_temp", "temp"),
    ("y_humidity", "humidity"),
    ("y_uv_index", "uv_index"),
    ("y_wind_speed", "wind_speed"),
    ("y_wind_u", "wind_u"),
    ("y_wind_v", "wind_v"),
    ("y_raining", "raining"),
]
DELTA_PAIRS: list[tuple[str, str, str]] = [
    ("yd_aqi", "aqi", "y_aqi"),
    ("yd_temp", "temp", "y_temp"),
    ("yd_humidity", "humidity", "y_humidity"),
    ("yd_uv_index", "uv_index", "y_uv_index"),
    ("yd_wind_speed", "wind_speed", "y_wind_speed"),
]


def parse_utc(ts: str | None) -> datetime | None:
    if ts is None:
        return None
    dt = datetime.fromisoformat(ts)
    return dt.astimezone(UTC) if dt.tzinfo else dt.replace(tzinfo=UTC)


def add_recency_weight(
    df: pl.DataFrame, half_life_days: float, is_train: bool
) -> pl.DataFrame:
    if not is_train:
        return df.with_columns(
            pl.lit(1.0).cast(pl.Float64).alias("wind_recency_weight")
        )
    t_end = df["time"].max()
    age_days = (pl.lit(t_end) - pl.col("time")).dt.total_hours().cast(pl.Float64) / 24.0
    raw_w = (-(math.log(2.0) / half_life_days) * age_days).exp()
    weighted = df.with_columns(raw_w.alias("_w"))
    mean_w = float(np.mean(weighted["_w"].to_numpy()))
    return weighted.with_columns(
        (pl.col("_w") / mean_w).alias("wind_recency_weight")
    ).drop("_w")


def fit_standard_scaler(
    df: pl.DataFrame, cols: list[str]
) -> dict[str, dict[str, float]]:
    params: dict[str, dict[str, float]] = {}
    for col in cols:
        arr = df[col].cast(pl.Float64).to_numpy()
        mu = float(np.mean(arr))
        sd = float(np.std(arr, ddof=0))
        params[col] = {"mean": mu, "std": sd if sd > 1e-12 else 1.0}
    return params


def apply_standard_scaler(
    df: pl.DataFrame, params: dict[str, dict[str, float]]
) -> pl.DataFrame:
    return df.with_columns(
        [
            ((pl.col(c).cast(pl.Float64) - params[c]["mean"]) / params[c]["std"]).alias(
                c
            )
            for c in params
        ]
    )


def build_sequence_arrays(
    scaled_df: pl.DataFrame,
    raw_df: pl.DataFrame,
    feature_cols: list[str],
    target_scaler: dict[str, dict[str, float]],
    window: int = 72,
) -> dict[str, np.ndarray]:
    feat_mat = scaled_df.select(feature_cols).to_numpy().astype(np.float32)
    y_raw = raw_df.select(SEQ_TARGET_COLS).to_numpy().astype(np.float32)
    y_scaled = np.column_stack(
        [
            (y_raw[:, i] - target_scaler[c]["mean"]) / target_scaler[c]["std"]
            for i, c in enumerate(SEQ_TARGET_COLS)
        ]
    ).astype(np.float32)
    times_h = raw_df["time"].dt.epoch("s").to_numpy() // 3600
    times_iso = np.array([str(t) for t in raw_df["time"].to_list()], dtype=object)
    valid_ends = [
        end
        for end in range(window - 1, feat_mat.shape[0])
        if (times_h[end] - times_h[end - window + 1]) == (window - 1)
    ]
    idx = np.array(valid_ends, dtype=np.int64)
    return {
        "X": np.stack(
            [feat_mat[end - window + 1 : end + 1] for end in valid_ends], axis=0
        ),
        "y_scaled": y_scaled[idx],
        "y_raw": y_raw[idx],
        "y_raining": raw_df["y_raining"].to_numpy().astype(np.int8)[idx],
        "y_rain_wet": raw_df["y_rain_wet"]
        .cast(pl.Float64)
        .fill_null(float("nan"))
        .to_numpy()
        .astype(np.float32)[idx],
        "times": times_iso[idx],
        "feature_cols": np.array(feature_cols, dtype=object),
        "target_cols": np.array(SEQ_TARGET_COLS, dtype=object),
    }


def build_series_variant(df: pl.DataFrame) -> pl.DataFrame:
    hour = pl.col("time").dt.hour().cast(pl.Float64)
    doy = pl.col("time").dt.ordinal_day().cast(pl.Float64)
    base = [
        "time",
        "aqi",
        "pm25",
        "temp",
        "humidity",
        "pressure",
        "wind_speed",
        "wind_u",
        "wind_v",
        "rain_mm",
        "raining",
        "cloud_cover",
        "uv_index",
    ]
    return df.select([*base, *TARGET_COLS]).with_columns(
        (2.0 * math.pi * hour / 24.0).sin().alias("fourier_day_sin_1"),
        (2.0 * math.pi * hour / 24.0).cos().alias("fourier_day_cos_1"),
        (4.0 * math.pi * hour / 24.0).sin().alias("fourier_day_sin_2"),
        (4.0 * math.pi * hour / 24.0).cos().alias("fourier_day_cos_2"),
        (2.0 * math.pi * doy / 365.25).sin().alias("fourier_year_sin_1"),
        (2.0 * math.pi * doy / 365.25).cos().alias("fourier_year_cos_1"),
        (4.0 * math.pi * doy / 365.25).sin().alias("fourier_year_sin_2"),
        (4.0 * math.pi * doy / 365.25).cos().alias("fourier_year_cos_2"),
    )


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_true - y_pred
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - np.sum(err**2) / ss_tot) if ss_tot > 0 else 0.0
    return {"rmse": round(rmse, 4), "mae": round(mae, 4), "r2": round(r2, 4)}


def compute_baseline_metrics(
    splits: dict[str, pl.DataFrame],
) -> dict[str, dict[str, dict[str, float]]]:
    out: dict[str, dict[str, dict[str, float]]] = {}
    for name, df in splits.items():
        res = {
            t: regression_metrics(
                df[t].cast(pl.Float64).to_numpy(), df[b].cast(pl.Float64).to_numpy()
            )
            for t, b in BASELINE_PAIRS
        }
        wet = df.filter(pl.col("y_raining") == 1)
        res["y_rain_wet_mm"] = regression_metrics(
            np.expm1(wet["y_rain_wet"].to_numpy()), wet["rain_mm"].to_numpy()
        )
        out[name] = res
    return out


def verify_exports(
    raw_splits: dict[str, pl.DataFrame],
    scaled_splits: dict[str, pl.DataFrame],
    seq_splits: dict[str, dict[str, np.ndarray]],
    feature_scaler: dict[str, dict[str, float]],
    target_scaler: dict[str, dict[str, float]],
    feature_cols: list[str],
    splits_meta: dict[str, Any],
    clean_df: pl.DataFrame,
    tabular_full: pl.DataFrame,
    cfg: dict[str, Any],
    log_cols: list[str] | None = None,
    skew_method: str | None = None,
    yj_lambdas: dict[str, float] | None = None,
) -> None:
    non_cond = [c for c in TARGET_COLS if c != "y_rain_wet"]
    window = int(cfg["time"]["seq_window_hours"])
    if (
        splits_meta["gaps_hours"]["train_to_val"] != 48
        or splits_meta["gaps_hours"]["val_to_test"] != 48
    ):
        raise ParityError(f"Expected 48h embargo gaps, got {splits_meta['gaps_hours']}")

    for name in ("train", "val", "test"):
        tr, ts = raw_splits[name], scaled_splits[name]
        steps = (
            tr.select((pl.col("time") - pl.col("time").shift(1)).dt.total_hours())
            .drop_nulls()["time"]
            .to_list()
        )
        if any(s != 1 for s in steps):
            raise ParityError(f"Split '{name}' is not strictly hourly continuous")
        if tr.columns != ts.columns:
            raise SchemaMismatchError(
                f"Column mismatch between tab_raw and tab_scaled in '{name}'"
            )
        bad_nulls = [
            c
            for c in [*feature_cols, *non_cond]
            if tr[c].null_count() > 0 or ts[c].null_count() > 0
        ]
        if bad_nulls:
            raise SchemaMismatchError(
                f"Unexpected nulls in split '{name}': {bad_nulls}"
            )
        if seq_splits[name]["X"].shape[1:] != (window, len(feature_cols)):
            raise SchemaMismatchError(
                f"Invalid seq shape in '{name}': {seq_splits[name]['X'].shape}"
            )
        for yd_c, base_c, y_c in DELTA_PAIRS:
            if not np.allclose(
                tr[yd_c].to_numpy() + tr[base_c].to_numpy(),
                tr[y_c].to_numpy(),
                atol=1e-6,
            ):
                raise ParityError(f"Delta inverse failed on '{yd_c}' in '{name}'")

    for col in feature_cols:
        arr = scaled_splits["train"][col].to_numpy()
        mu = float(np.mean(arr))
        sd = float(np.std(arr))
        if abs(mu) > 1e-6 or abs(sd - 1.0) > 1e-4:
            raise ParityError(f"Train scaler drift on '{col}': mean={mu}, std={sd}")

    rebuilt = build_features(
        clean_df,
        cfg,
        with_targets=False,
        log_cols=log_cols,
        skew_method=skew_method,
        yj_lambdas=yj_lambdas,
    )
    joined = (
        rebuilt.tail(72)
        .select(["time", *feature_cols])
        .join(
            tabular_full.select(["time", *feature_cols]),
            on="time",
            how="inner",
            suffix="_hist",
        )
    )
    for col in feature_cols:
        if not np.allclose(
            joined[col].to_numpy(),
            joined[f"{col}_hist"].to_numpy(),
            atol=1e-9,
            equal_nan=True,
        ):
            raise ParityError(f"Live-built feature mismatch on '{col}'")


def run_p4(
    root: Path,
    cfg: dict[str, Any],
    log_cols: list[str] | None = None,
    skew_method: str | None = None,
) -> dict[str, Any]:
    proc_dir = root / cfg["paths"]["processed_dir"]
    splits_dir = root / cfg["paths"]["splits_dir"]
    for req in ("manifest.json", "clean_hourly.parquet", "tabular_full.parquet"):
        if not (proc_dir / req).is_file():
            raise DataMissingError(f"Missing {proc_dir / req}; run stages p1–p3 first")

    yj_path = proc_dir / "yeojohnson_lambdas.json"
    yj_lambdas = (
        json.loads(yj_path.read_text(encoding="utf-8")) if yj_path.is_file() else None
    )

    manifest = json.loads((proc_dir / "manifest.json").read_text(encoding="utf-8"))
    clean_df = pl.read_parquet(proc_dir / "clean_hourly.parquet").sort("time")
    tabular = pl.read_parquet(proc_dir / "tabular_full.parquet").sort("time")
    feature_cols: list[str] = list(manifest["feature_cols"])
    non_cond = [c for c in TARGET_COLS if c != "y_rain_wet"]

    usable = tabular.filter(
        pl.all_horizontal([pl.col(c).is_not_null() for c in [*feature_cols, *non_cond]])
    ).sort("time")
    sp = cfg["splits"]
    tr_s, tr_e = parse_utc(sp["train_start"]), parse_utc(sp["train_end"])
    va_s, va_e = parse_utc(sp["val_start"]), parse_utc(sp["val_end"])
    te_s, te_e = parse_utc(sp["test_start"]), parse_utc(sp["test_end"])

    half_life = float(cfg["features"]["recency_half_life_days"])
    raw_splits = {
        "train": add_recency_weight(
            usable.filter((pl.col("time") >= tr_s) & (pl.col("time") <= tr_e)),
            half_life,
            True,
        ),
        "val": add_recency_weight(
            usable.filter((pl.col("time") >= va_s) & (pl.col("time") <= va_e)),
            half_life,
            False,
        ),
        "test": add_recency_weight(
            usable.filter(
                (pl.col("time") >= te_s)
                & (pl.col("time") <= te_e if te_e else pl.lit(True))
            ),
            half_life,
            False,
        ),
    }

    feature_scaler = fit_standard_scaler(raw_splits["train"], feature_cols)
    target_scaler = fit_standard_scaler(raw_splits["train"], SEQ_TARGET_COLS)
    (proc_dir / "scalers.json").write_text(
        json.dumps({"features": feature_scaler, "targets": target_scaler}, indent=2),
        encoding="utf-8",
    )

    window = int(cfg["time"]["seq_window_hours"])
    horizon_hours = int(cfg["time"].get("horizon_hours", 24))
    clean_live = tabular.filter(
        pl.all_horizontal([pl.col(c).is_not_null() for c in feature_cols])
    ).sort("time")
    live_ready = clean_live.tail(horizon_hours)
    if live_ready.height > 0:
        infer_raw = live_ready.select(["time", *feature_cols])
        infer_scaled = apply_standard_scaler(infer_raw, feature_scaler)
        infer_series = build_series_variant(live_ready)
        infer_raw.write_parquet(proc_dir / "inference_raw.parquet")
        infer_scaled.write_parquet(proc_dir / "inference_scaled.parquet")
        infer_series.write_parquet(proc_dir / "inference_series.parquet")

    seq_live = clean_live.tail(window + horizon_hours - 1)
    if seq_live.height >= window:
        seq_scaled = apply_standard_scaler(
            seq_live.select(["time", *feature_cols]), feature_scaler
        )
        feat_mat = seq_scaled.select(feature_cols).to_numpy().astype(np.float32)
        times_arr = seq_scaled["time"].dt.to_string("%Y-%m-%dT%H:%M:%S%z").to_numpy()
        n_win = seq_scaled.height - window + 1
        x_infer = np.stack(
            [feat_mat[i : i + window] for i in range(n_win)], axis=0
        ).astype(np.float32)
        t_infer = times_arr[window - 1 :]
        cast(Any, np.savez)(
            proc_dir / "inference_seq.npz",
            X=x_infer,
            times=t_infer,
            feature_cols=np.array(feature_cols),
        )
    tab_cols = ["time", *feature_cols, *TARGET_COLS, "wind_recency_weight"]
    scaled_splits: dict[str, pl.DataFrame] = {}
    seq_splits: dict[str, dict[str, np.ndarray]] = {}
    splits_meta: dict[str, Any] = {}

    for name, df in raw_splits.items():
        sdir = splits_dir / name
        sdir.mkdir(parents=True, exist_ok=True)
        tab_raw = df.select(tab_cols)
        tab_scaled = apply_standard_scaler(tab_raw, feature_scaler)
        seq_data = build_sequence_arrays(
            tab_scaled, tab_raw, feature_cols, target_scaler, window=window
        )
        series_df = build_series_variant(df)

        tab_raw.write_parquet(sdir / f"tab_raw_{name}.parquet")
        tab_scaled.write_parquet(sdir / f"tab_scaled_{name}.parquet")
        cast(Any, np.savez)(sdir / f"seq_{name}.npz", **seq_data)
        series_df.write_parquet(sdir / f"series_{name}.parquet")

        raw_splits[name] = tab_raw
        scaled_splits[name] = tab_scaled
        seq_splits[name] = seq_data
        splits_meta[name] = {
            "rows": tab_raw.height,
            "start_utc": str(tab_raw["time"].min()),
            "end_utc": str(tab_raw["time"].max()),
            "smog_nov_jan_rows": int(
                tab_raw.filter(pl.col("time").dt.month().is_in([11, 12, 1])).height
            ),
            "seq_shape": list(seq_data["X"].shape),
            "tab_raw_cols": tab_raw.width,
            "tab_scaled_cols": tab_scaled.width,
            "series_cols": series_df.width,
        }

    t_tr_max: datetime = raw_splits["train"]["time"][-1]
    t_val_min: datetime = raw_splits["val"]["time"][0]
    t_val_max: datetime = raw_splits["val"]["time"][-1]
    t_te_min: datetime = raw_splits["test"]["time"][0]
    splits_meta["gaps_hours"] = {
        "train_to_val": int((t_val_min - t_tr_max).total_seconds() // 3600) - 1,
        "val_to_test": int((t_te_min - t_val_max).total_seconds() // 3600) - 1,
    }
    (proc_dir / "splits.json").write_text(
        json.dumps(splits_meta, indent=2), encoding="utf-8"
    )

    baseline = compute_baseline_metrics(raw_splits)
    (proc_dir / "baseline_metrics.json").write_text(
        json.dumps(baseline, indent=2), encoding="utf-8"
    )
    verify_exports(
        raw_splits,
        scaled_splits,
        seq_splits,
        feature_scaler,
        target_scaler,
        feature_cols,
        splits_meta,
        clean_df,
        tabular,
        cfg,
        log_cols=log_cols,
        skew_method=skew_method,
        yj_lambdas=yj_lambdas,
    )
    return {
        "raw_splits": raw_splits,
        "splits_meta": splits_meta,
        "baseline": baseline,
        "feature_cols": feature_cols,
    }
