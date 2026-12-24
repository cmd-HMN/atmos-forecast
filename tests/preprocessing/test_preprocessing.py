from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from common.config import PROJECT_ROOT, load_yaml_config
from common.exceptions import LeakageError, ParityError, SchemaMismatchError
from preprocessing.cli.parser import build_parser
from preprocessing.stages.features_base import (
    add_yeojohnson_copies,
    build_base_features,
    fit_yeojohnson_lambdas,
)
from preprocessing.stages.features_lag import (
    TARGET_COLS,
    assert_no_leakage,
    build_features,
)
from preprocessing.stages.ingest import (
    _bridge_short_gaps,
    apply_physical_bounds,
    assert_hourly_continuity,
    assert_parity,
    causal_ffill_and_drop,
    derive_raining,
    schema_diff,
    snap_to_hour,
)
from preprocessing.stages.splits import apply_standard_scaler, fit_standard_scaler


def _synthetic_hourly(n: int = 620) -> pl.DataFrame:
    rng = np.random.default_rng(123)
    start = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)
    times = [start + timedelta(hours=i) for i in range(n)]
    idx = np.arange(n, dtype=np.float64)
    return pl.DataFrame(
        {
            "time": times,
            "temp": 22.0 + 4.0 * np.sin(idx * 2 * np.pi / 24.0),
            "humidity": np.clip(
                60.0 - 15.0 * np.sin(idx * 2 * np.pi / 24.0), 10.0, 99.0
            ),
            "pressure": 1012.0 + 2.0 * np.cos(idx * 2 * np.pi / 12.0),
            "wind_speed": np.clip(2.0 + rng.normal(0, 0.3, n), 0.1, 20.0),
            "wind_deg": (idx * 15.0) % 360.0,
            "rain_mm": np.where(idx % 30 == 0, 1.2, 0.0),
            "cloud_cover": np.clip(30.0 + rng.normal(0, 5.0, n), 0.0, 100.0),
            "dew_point": 15.0 + 2.0 * np.sin(idx * 2 * np.pi / 24.0),
            "shortwave_rad": np.clip(
                400.0 * np.sin(idx * 2 * np.pi / 24.0), 0.0, 1000.0
            ),
            "wind_gust": np.clip(3.5 + rng.normal(0, 0.3, n), 0.5, 30.0),
            "uv_index": np.clip(6.0 * np.sin(idx * 2 * np.pi / 24.0), 0.0, 12.0),
            "aqi": np.clip(140.0 + rng.normal(0, 10.0, n), 10.0, 400.0),
            "pm25": np.clip(65.0 + rng.normal(0, 5.0, n), 5.0, 250.0),
            "pm10": np.clip(95.0 + rng.normal(0, 8.0, n), 5.0, 350.0),
            "no2": np.clip(35.0 + rng.normal(0, 4.0, n), 1.0, 150.0),
            "co": np.clip(900.0 + rng.normal(0, 50.0, n), 100.0, 4000.0),
            "so2": np.clip(15.0 + rng.normal(0, 2.0, n), 1.0, 80.0),
            "o3": np.clip(60.0 + rng.normal(0, 6.0, n), 1.0, 200.0),
            "dust": np.clip(12.0 + rng.normal(0, 3.0, n), 0.0, 200.0),
            "aod": np.clip(0.5 + rng.normal(0, 0.05, n), 0.05, 3.0),
            "raining": np.where(idx % 30 == 0, 1, 0),
        }
    )


def test_snap_to_hour__prefers_exact_hour_and_drops_stray_subhourly() -> None:
    df = pl.DataFrame(
        {
            "time": [
                "2026-12-05T10:00:00+05:00",
                "2026-12-05T10:15:00+05:00",
                "2026-12-05T11:15:00+05:00",
            ],
            "temp": [18.0, 18.5, 19.2],
        }
    )
    out, stats, snapped = snap_to_hour(df)
    assert out.height == 2
    assert stats["sub_hourly_snapped"] == 2
    assert stats["duplicates_removed"] == 1
    assert len(snapped) == 2
    assert float(out["temp"][0]) == 18.0
    assert float(out["temp"][1]) == 19.2


def test_assert_hourly_continuity__raises_parity_error_on_gap() -> None:
    df = pl.DataFrame(
        {
            "time": [
                datetime(2026, 1, 1, 0, tzinfo=UTC),
                datetime(2026, 1, 1, 3, tzinfo=UTC),
            ],
            "temp": [10.0, 11.0],
        }
    )
    with pytest.raises(ParityError, match="not strictly hourly"):
        assert_hourly_continuity(df, "Test frame")


def test_assert_parity__ignores_sparse_historical_live_rows() -> None:
    base = datetime(2026, 1, 1, 0, tzinfo=UTC)
    raw = pl.DataFrame(
        {
            "time": [base + timedelta(hours=i) for i in range(3)],
            "temp": [10.0, 11.0, 12.0],
        }
    )
    live = pl.DataFrame(
        {
            "time": [base, base + timedelta(hours=5)],
            "temp": [10.0, 12.0],
        }
    )
    assert_parity(raw, live, {})


def test_bridge_short_gaps__ffills_up_to_24h_and_keeps_long_gaps() -> None:
    short_df = pl.DataFrame(
        {
            "time": [
                datetime(2026, 12, 18, 18, tzinfo=UTC),
                datetime(2026, 12, 19, 1, tzinfo=UTC),
            ],
            "temp": [15.0, 12.0],
        }
    )
    bridged = _bridge_short_gaps(short_df, max_gap_hours=24)
    assert bridged.height == 8
    assert_hourly_continuity(bridged, "Bridged frame")
    assert float(bridged["temp"][3]) == 15.0
    assert float(bridged["temp"][-1]) == 12.0

    long_df = pl.DataFrame(
        {
            "time": [
                datetime(2026, 12, 15, 0, tzinfo=UTC),
                datetime(2026, 12, 18, 0, tzinfo=UTC),
            ],
            "temp": [15.0, 12.0],
        }
    )
    unchanged = _bridge_short_gaps(long_df, max_gap_hours=24)
    assert unchanged.height == 2


def test_schema_diff__raises_on_missing_required_col() -> None:
    df_a = pl.DataFrame({"time": [datetime(2026, 1, 1, tzinfo=UTC)], "temp": [20.0]})
    df_b = pl.DataFrame({"time": [datetime(2026, 1, 1, tzinfo=UTC)]})
    with pytest.raises(SchemaMismatchError, match="missing required columns"):
        schema_diff(df_a, df_b, ["time", "temp"], {})


def test_bounds_and_causal_ffill__clips_and_drops_long_gaps() -> None:
    cfg = load_yaml_config(PROJECT_ROOT / "sample.config.yaml")
    df = pl.DataFrame(
        {
            "time": [datetime(2026, 1, 1, h, tzinfo=UTC) for h in range(6)],
            "aqi": [100.0, 550.0, 120.0, 130.0, 140.0, 150.0],
            "o3": [20.0, -5.0, None, None, None, None],
            "rain_mm": [0.0, 0.2, 0.0, 0.0, 0.0, 0.0],
        }
    )
    bounded, fixes = apply_physical_bounds(df, cfg["bounds"])
    assert fixes["aqi_clipped"] == 1
    assert fixes["o3_clipped_min"] == 1
    assert float(bounded["aqi"][1]) == 500.0
    assert float(bounded["o3"][1]) == 0.0
    clean, gap_times, stats = causal_ffill_and_drop(bounded, limit=3)
    assert len(gap_times) == 3
    assert stats["rows_dropped_long_gap"] == 1
    assert clean.height == 5


def test_features_and_no_leakage__passes_and_scales_cleanly() -> None:
    cfg = load_yaml_config(PROJECT_ROOT / "sample.config.yaml")
    df = derive_raining(_synthetic_hourly(620))
    base = build_base_features(df, cfg)
    assert {"wind_u", "wind_v", "hour_sin", "aqi_band", "wind_speed_anom_30d"} <= set(
        base.columns
    )

    tab = build_features(df, cfg, with_targets=True)
    feat_cols = [
        c
        for c in tab.columns
        if c not in {"time", "aqi_band"} and c not in set(TARGET_COLS)
    ]
    assert len(feat_cols) <= 165
    assert_no_leakage(df, cfg, feat_cols, TARGET_COLS, cutoff_idx=500)

    usable = tab.filter(pl.all_horizontal([pl.col(c).is_not_null() for c in feat_cols]))
    scaler = fit_standard_scaler(usable, feat_cols[:5])
    scaled = apply_standard_scaler(usable, scaler)
    for col in feat_cols[:5]:
        assert abs(float(np.mean(scaled[col].to_numpy()))) < 1e-6


def test_assert_no_leakage__raises_if_target_passed_as_feature() -> None:
    cfg = load_yaml_config(PROJECT_ROOT / "sample.config.yaml")
    df = derive_raining(_synthetic_hourly(620))
    with pytest.raises(LeakageError, match="Temporal leakage"):
        assert_no_leakage(df, cfg, ["y_aqi"], TARGET_COLS, cutoff_idx=500)


def test_yeojohnson__fits_only_on_train_and_transforms_cleanly() -> None:
    cfg = load_yaml_config(PROJECT_ROOT / "sample.config.yaml")
    df = derive_raining(_synthetic_hourly(620))
    train_end_iso = df["time"][300].isoformat()
    lambdas_orig = fit_yeojohnson_lambdas(df, ["pm25", "aod"], train_end_iso)

    perturbed = (
        df.with_row_index("_i")
        .with_columns(
            pl.when(pl.col("_i") > 300)
            .then(pl.col("pm25") * 5.0 + 100.0)
            .otherwise(pl.col("pm25"))
            .alias("pm25")
        )
        .drop("_i")
    )
    lambdas_pert = fit_yeojohnson_lambdas(perturbed, ["pm25", "aod"], train_end_iso)
    assert lambdas_orig == lambdas_pert

    yj_df = add_yeojohnson_copies(df, lambdas_orig)
    assert {"pm25_yj", "aod_yj"} <= set(yj_df.columns)
    assert yj_df["pm25_yj"].null_count() == 0

    only_yj = build_base_features(
        df, cfg, skew_method="yeojohnson", yj_lambdas=lambdas_orig
    )
    assert "pm25_yj" in only_yj.columns
    assert "pm25_log" not in only_yj.columns

    both_df = build_base_features(df, cfg, skew_method="both", yj_lambdas=lambdas_orig)
    assert {"pm25_log", "pm25_yj"} <= set(both_df.columns)


def test_preprocess_cli_parser__parses_stage_log_cols_and_push() -> None:
    args = build_parser().parse_args(
        [
            "--stage",
            "p2",
            "--log-cols",
            "pm25",
            "co",
            "--skew-method",
            "yeojohnson",
            "--push",
            "--skip-plots",
            "--norich",
        ]
    )
    assert args.stage == "p2"
    assert args.log_cols == ["pm25", "co"]
    assert args.skew_method == "yeojohnson"
    assert args.push is True
    assert args.skip_plots is True
    assert args.norich is True
