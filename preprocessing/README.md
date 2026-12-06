<div align="center">

# AgentWeather Preprocessing Layer

Leakage-free feature engineering, archive-to-live parity alignment, and multi-model dataset export pipeline for 24-hour weather and AQI forecasting.

![Python](https://img.shields.io/badge/python-3.12+-3776AB?logo=python&logoColor=white)
![Polars](https://img.shields.io/badge/polars-2.1+-CD792C?logo=polars&logoColor=white)
![Plots](https://img.shields.io/badge/plots-11%20charts-11557C)
![Horizon](https://img.shields.io/badge/horizon-24h-1b9e77)
![Embargo](https://img.shields.io/badge/split%20gap-48h-d95f02)
![Hopsworks](https://img.shields.io/badge/storage-Hopsworks-00A699)
![License](https://img.shields.io/badge/license-MIT-green)

</div>

---

The `preprocessing` package converts raw Open-Meteo archive and live hourly CSVs into verified, leakage-free datasets tailored for four model families: tree ensembles (`tab_raw`), regularized linear models (`tab_scaled`), 72-hour LSTM sequences (`seq_*.npz`), and statistical time-series models (`series_*.parquet`). Every table, plot, and metric below regenerates dynamically from the live dataset snapshot.

Contents

- [Why These Choices Were Made](#why-these-choices-were-made)
  - [Notebooks & Module Architecture](#notebooks--module-architecture)
- [Quick Start (CLI)](#quick-start-cli)
- [Configuration (`config.yaml`) & Generated Artifacts](#configuration-configyaml--generated-artifacts)
- [Data Ingestion, Parity & Physical Cleaning](#data-ingestion-parity--physical-cleaning)
- [Domain Transforms & Base Features](#domain-transforms--base-features)
- [Causal Lags, Horizon Targets & Leakage Guard](#causal-lags-horizon-targets--leakage-guard)
- [Chronological Splits, Scaling & Model Exports](#chronological-splits-scaling--model-exports)

---

## Why These Choices Were Made

| Design Choice | Alternative Considered | Why This Was Chosen |
| --- | --- | --- |
| **Parameter-free `log1p`** alongside raw columns | Yeo-Johnson power transform | EDA showed 8 of 9 skewed columns have Yeo-Johnson `lambda ≈ 0`; `log1p` needs zero fitted parameters (zero train/val leakage or live drift) and has an exact `expm1` inverse. |
| **Retain all flagged spikes** | Rolling-MAD clipping / deletion | Flagged points (<0.5%) are real convective gusts, summer dust storms, and winter smog inversions; clipping destroys extreme-event signal. |
| **Causal 3-hour forward fill** (drop longer gaps) | Linear / spline interpolation | Interpolation uses future observations and leaks across gaps; short causal ffill (`limit=3h`) preserves causality. |
| **Drop weekday & 168h lags** (~145 compact features) | Full 168h lag grid + weekday dummies | MSTL showed weekly seasonality is <5% everywhere; compact diurnal lags (`1..48h`) + `hour x month` interactions reduce overfitting. |
| **48-hour embargo chronological splits** | Random split or contiguous split | Random splits leak temporal autocorrelation; 48h embargo gaps ensure 48h lags and 24h targets never cross split boundaries while every split retains a full Nov–Jan smog season. |
| **Past-only `wind_speed` anomaly + recency weights** | Global detrending or dropping wind | Addresses the multi-year downward wind shift (`-29.7%`) strictly causally without touching future rows. |
| **Four synchronized dataset variants** | Single flat CSV | Trees need unscaled raw values (`tab_raw`), linear models need train-standardized features (`tab_scaled`), LSTMs need gap-free 72h tensors (`seq_*.npz`), and SARIMAX/Prophet need Fourier calendar series (`series_*.parquet`). |

### Notebooks & Module Architecture

| Responsibility | Notebook | Python Module |
| --- | --- | --- |
| Ingestion, UTC `:15` snapping, parity & physical bounds | [preprocess_p1.ipynb](notebooks/preprocess_p1.ipynb) | `preprocessing.stages.ingest` |
| Wind vectors, `log1p`, cyclical time & 30d wind anomaly | [preprocess_p2.ipynb](notebooks/preprocess_p2.ipynb) | `preprocessing.stages.features_base` |
| Causal lags, rolling stats, `t+24` targets, leakage & live checks | [preprocess_p3.ipynb](notebooks/preprocess_p3.ipynb) | `preprocessing.stages.features_lag` |
| 48h-gap splits, train-only scalers, exports, checks & baselines | [preprocess_p4.ipynb](notebooks/preprocess_p4.ipynb) | `preprocessing.stages.splits` |

---

## Quick Start (CLI)

```bash
uv run preprocess
uv run preprocess --log-cols pm25 pm10 co dust
uv run preprocess --fetch-live --push
uv run preprocess --skip-plots --no-readme
```

Logs (including full tracebacks on error) are saved to `log/preprocess.log`.

---

## Configuration (`config.yaml`) & Generated Artifacts

*Generated dynamically on **2026-12-06 03:18 UTC** from the live dataset snapshot.*

### Active `config.yaml` Settings Applied

| Section | Parameter | Active Value |
| --- | --- | --- |
| `time` | `horizon_hours` / `ffill_limit_hours` / `embargo_hours` | `24h` / `3h` / `48h` |
| `time` | `seq_window_hours` / `min_live_context_hours` | `72h` / `72h` |
| `splits` | `train` | `2022-09-01T00:00:00+00:00` -> `2024-08-31T23:00:00+00:00` |
| `splits` | `val` | `2024-09-03T00:00:00+00:00` -> `2025-08-31T23:00:00+00:00` |
| `splits` | `test` | `2025-09-03T00:00:00+00:00` -> `latest` |
| `features` | `log1p_cols` (9) | `dust, co, pm10, so2, pm25, no2, wind_speed, wind_gust, rain_mm` |
| `features` | `lags_primary` / `lags_driver` / `lags_compact` | `[1, 2, 3, 6, 12, 24, 48]` / `[1, 24, 48]` / `[24]` |
| `features` | `wind_anom_window_hours` / `recency_half_life_days` | `720h` / `365.0d` |

### Generated Files (`dataset/processed/`)

| File Path | Size (MB) |
| --- | ---: |
| `dataset/processed/baseline_metrics.json` | 0.0 |
| `dataset/processed/clean_hourly.parquet` | 1.26 |
| `dataset/processed/features_base.parquet` | 2.22 |
| `dataset/processed/manifest.json` | 0.0 |
| `dataset/processed/parity_report.json` | 0.0 |
| `dataset/processed/scalers.json` | 0.01 |
| `dataset/processed/splits/test/seq_test.npz` | 436.02 |
| `dataset/processed/splits/test/series_test.parquet` | 0.52 |
| `dataset/processed/splits/test/tab_raw_test.parquet` | 3.45 |
| `dataset/processed/splits/test/tab_scaled_test.parquet` | 3.89 |
| `dataset/processed/splits/train/seq_train.npz` | 695.64 |
| `dataset/processed/splits/train/series_train.parquet` | 0.75 |
| `dataset/processed/splits/train/tab_raw_train.parquet` | 5.32 |
| `dataset/processed/splits/train/tab_scaled_train.parquet` | 5.76 |
| `dataset/processed/splits/val/seq_val.npz` | 344.87 |
| `dataset/processed/splits/val/series_val.parquet` | 0.44 |
| `dataset/processed/splits/val/tab_raw_val.parquet` | 2.82 |
| `dataset/processed/splits/val/tab_scaled_val.parquet` | 3.24 |
| `dataset/processed/splits.json` | 0.0 |
| `dataset/processed/tabular_full.parquet` | 11.0 |

---

## Data Ingestion, Parity & Physical Cleaning

| Metric | Result |
| --- | --- |
| Clean Hourly Shape | `37377` rows × `22` cols |
| Raw / Live Snapped Sub-Hourly Rows | `19` / `3` |
| Overlap Hours / Flagged Columns | `24` / `[]` |
| Physical Bound Fixes / Gap-Filled / Long-Gap Dropped | `151` / `0` / `0` |

### Physical Bound Fixes Applied

| Rule | Rows Fixed |
| --- | ---: |
| `aqi_clipped` | 9 |
| `o3_clipped_min` | 4 |
| `uv_zeroed_at_night` | 44 |
| `wind_gust_raised_to_speed` | 94 |

### Dropped Columns & Reasons

| Dropped Column | Reason |
| --- | --- |
| `location` | Constant single-city metadata |
| `lat` | Constant latitude metadata |
| `lon` | Constant longitude metadata |
| `surface_pressure` | Near-duplicate of pressure |
| `feels_like` | Formula clone of temp and humidity |
| `uv_clear_sky` | Near-duplicate of uv_index |
| `direct_rad` | Redundant component of shortwave_rad |
| `diffuse_rad` | Redundant component of shortwave_rad |
| `weather_code` | Redundant categorical encoding |
| `is_day` | Redundant with cyclical hour |
| `rain_prob` | Live-only forecast probability |
| `time_local` | Redundant local timestamp string |

### Clean Hourly DataFrame Preview (`clean_hourly.parquet`)

| time | aqi | pm25 | temp | humidity | wind_speed | rain_mm | raining |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2022-08-31 19:00:00` | 176.0 | 81.0 | 28.4 | 70.0 | 1.63 | 0.0 | 0 |
| `2022-08-31 20:00:00` | 174.0 | 74.7 | 27.8 | 72.0 | 1.68 | 0.0 | 0 |
| `2022-08-31 21:00:00` | 172.0 | 69.6 | 27.2 | 74.0 | 1.46 | 0.0 | 0 |
| `2022-08-31 22:00:00` | 170.0 | 65.9 | 26.5 | 78.0 | 1.58 | 0.0 | 0 |
| `2022-08-31 23:00:00` | 167.0 | 64.0 | 26.3 | 78.0 | 1.77 | 0.0 | 0 |

![Clean Hourly Overview](../assets/preprocess/p1_overview.png)

*Explanation (live snapshot):* Full-timeline overview across `37377` strictly hourly UTC rows (`aqi`, `temp`, `humidity`, `wind_speed`) showing the archive (navy), live tail (orange), `22` snapped sub-hourly row(s) (magenta), and `0` gap-filled hour(s).

![Archive vs Live Comparison](../assets/preprocess/p1_archive_vs_live.png)

*Explanation (live snapshot):* Compares shared weather and air-quality series between archive and live (`overlap_hours=24`, `flagged=[]`) to confirm seamless unit, scale, and diurnal continuity into the live horizon.

---

## Domain Transforms & Base Features

### Base Features Preview (`features_base.parquet`, 43 cols)

| time | wind_u | wind_v | pm25_log | hour_sin | month_cos | aqi_band | wind_speed_anom_30d |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `2022-08-31 19:00:00` | -0.311 | 1.6 | 4.407 | -0.966 | -0.866 | Unhealthy | 0.0 |
| `2022-08-31 20:00:00` | -0.491 | 1.607 | 4.327 | -0.866 | -0.866 | Unhealthy | 0.025 |
| `2022-08-31 21:00:00` | -0.402 | 1.403 | 4.257 | -0.707 | -0.866 | Unhealthy | -0.13 |
| `2022-08-31 22:00:00` | -0.488 | 1.503 | 4.203 | -0.5 | -0.866 | Unhealthy | -0.007 |
| `2022-08-31 23:00:00` | 0.488 | 1.701 | 4.174 | -0.259 | -0.866 | Unhealthy | 0.146 |

![Log1p Histograms](../assets/preprocess/p2_log1p_histograms.png)

*Explanation (live snapshot):* Before-and-after histograms for all `9` skewed variables verify right-tail compression via parameter-free `log1p`, keeping original raw columns intact beside the `_log` copies with zero spike clipping.

![Wind Vectors](../assets/preprocess/p2_wind_vectors.png)

*Explanation (live snapshot):* Orthogonal wind vector scatter (`wind_u` vs `wind_v` colored by `wind_speed`) confirms smooth radial geometry free of `0°/360°` directional wrap-around discontinuities.

---

## Causal Lags, Horizon Targets & Leakage Guard

### Feature Group Breakdown (`145` Features + `14` Targets)

| Feature Group | Count | Examples |
| --- | ---: | --- |
| Raw cleaned sensors | 21 | `aqi, pm25, temp, humidity, pressure, wind_speed, rain_mm` |
| log1p skew transforms | 9 | `pm25_log, pm10_log, co_log, dust_log, wind_speed_log, rain_mm_log` |
| Wind vectors & 30d anomaly | 3 | `wind_u, wind_v, wind_speed_anom_30d` |
| Cyclical calendar & interactions | 8 | `hour_sin, hour_cos, month_sin, month_cos, hour_sin_x_month_sin` |
| Causal lags (1..48h) | 64 | `aqi_lag_1h, aqi_lag_24h, temp_lag_48h, pm25_lag_24h` |
| Rolling stats & rain recency | 26 | `aqi_roll_mean_24h, aqi_roll_std_24h, rain_mm_roll_sum_24h, hours_since_last_rain` |
| Short-term changes | 14 | `aqi_diff_1h, temp_diff_1h, pressure_diff_3h` |

### Live Prediction-Readiness Gate

| Check | Result |
| --- | --- |
| Latest Issue Time `t` (UTC) | `2026-12-06 03:00:00+00:00` |
| Forecast Target `t+24` (UTC) | `2026-12-07 03:00:00+00:00` |
| Latest Hour Zero Nulls | `PASS` |
| Schema Matches `tab_raw` | `PASS` |
| Continuous >=72h Context | `PASS` |
| Overall Readiness | `PASS` |

![AQI Issue-Time vs 24h Target](../assets/preprocess/p3_aqi_vs_target.png)

*Explanation (live snapshot):* Issue-time `aqi` plotted against `y_aqi` at `t+24` with the `y = x` persistence diagonal; test persistence RMSE is `28.4554` (`R²=0.6458`), highlighting smog build-ups and washouts where models must beat persistence.

![Temperature Issue-Time vs 24h Target](../assets/preprocess/p3_temp_vs_target.png)

*Explanation (live snapshot):* Issue-time `temp` aligns tightly along `y = x` with `y_temp` at `t+24` (test persistence RMSE `1.9722 °C`, `R²=0.938`), confirming why delta target `yd_temp` isolates synoptic weather shifts cleanly.

![Nulls per Row — Warm-Up & Horizon Tail](../assets/preprocess/p3_row_nulls.png)

*Explanation (live snapshot):* Verifies nulls occur strictly in the first 48 warm-up rows (48-hour lags) and final 24 rows (missing `t+24` targets), leaving zero interior nulls across all `145` features and non-conditional targets.

---

## Chronological Splits, Scaling & Model Exports

| Split | Rows | Nov–Jan Smog Rows | `tab_raw` / `tab_scaled` Cols | `series` Cols | Sequence Shape | UTC Range |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `train` | 17501 | 4416 | 161 / 161 | 35 | `[17430, 72, 145]` | `2022-09-02 19:00:00+00:00` -> `2024-08-31 23:00:00+00:00` |
| `val` | 8712 | 2208 | 161 / 161 | 35 | `[8641, 72, 145]` | `2024-09-03 00:00:00+00:00` -> `2025-08-31 23:00:00+00:00` |
| `test` | 10996 | 3028 | 161 / 161 | 35 | `[10925, 72, 145]` | `2025-09-03 00:00:00+00:00` -> `2026-12-05 03:00:00+00:00` |

Embargo gaps verified: `train -> val = 48h`, `val -> test = 48h`. All 6 hard verification checks (hourly continuity, zero export nulls, identical `tab_raw`/`tab_scaled` columns, train scaler `mean=0/std=1`, exact inverse transforms, and live-vs-history feature parity) passed.

![Chronological Splits](../assets/preprocess/p4_splits.png)

*Explanation (live snapshot):* Chronological `train` (`17501` rows), `val` (`8712` rows), and `test` (`10996` rows) partitions with shaded `48h`/`48h` embargo gaps and Nov–Jan smog seasons confirming full winter coverage in every split.

![Rows per Split per Month](../assets/preprocess/p4_rows_per_month.png)

*Explanation (live snapshot):* Calendar-month row counts verify full 12-month seasonal balance across `train`, `val`, and `test`, updating automatically as new live months accumulate into `test`.

![Per-Split Distribution — AQI vs Wind Speed](../assets/preprocess/p4_split_distributions.png)

*Explanation (live snapshot):* Per-split boxplots compare `aqi` (`train` median `153.0` -> `test` `159.0`, `3.9%`) against `wind_speed` (`train` median `2.09` -> `test` `1.47 m/s`, `-29.7%`), tracking live distribution shift across splits.

### Baseline Metrics (Value-at-`t` Persistence, Original Units)

| Target | Train RMSE | Val RMSE | Test RMSE | Test MAE | Test R² |
| --- | ---: | ---: | ---: | ---: | ---: |
| `y_aqi` | 24.3008 | 38.4258 | 28.4554 | 19.5127 | 0.6458 |
| `y_temp` | 1.9207 | 1.9833 | 1.9722 | 1.3493 | 0.938 |
| `y_humidity` | 10.2221 | 10.5293 | 9.9783 | 7.0456 | 0.7756 |
| `y_uv_index` | 0.5894 | 0.6864 | 0.515 | 0.1861 | 0.9382 |
| `y_wind_speed` | 1.3811 | 1.1557 | 1.0789 | 0.8017 | -0.3742 |
| `y_wind_u` | 2.0736 | 1.665 | 1.5486 | 1.1655 | -0.1214 |
| `y_wind_v` | 1.8115 | 1.4796 | 1.3091 | 0.9477 | -0.3891 |
| `y_raining` | 0.3333 | 0.3124 | 0.3221 | 0.1038 | -0.5726 |
| `y_rain_wet_mm` | 2.7163 | 2.7186 | 2.0767 | 1.0068 | -0.4913 |

![Baseline RMSE by Split](../assets/preprocess/p4_baseline_rmse.png)

*Explanation (live snapshot):* Persistence (`value-at-t`) baseline RMSE across all continuous targets (e.g. test `y_aqi=28.4554`, `y_temp=1.9722`, `y_wind_speed=1.0789`), providing the live original-unit benchmark every trained model must beat.
