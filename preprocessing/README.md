<div align="center">

# AgentWeather Preprocessing Layer

Leakage-free feature engineering, archive-to-live parity alignment, and multi-model dataset export pipeline for 24-hour weather and AQI forecasting.

![Python](https://img.shields.io/badge/python-3.12+-3776AB?logo=python&logoColor=white)
![Polars](https://img.shields.io/badge/polars-2.1+-CD792C?logo=polars&logoColor=white)
![Plots](https://img.shields.io/badge/plots-12%20charts-11557C)
![Horizon](https://img.shields.io/badge/horizon-24h-1b9e77)
![Embargo](https://img.shields.io/badge/split%20gap-48h-d95f02)
![Hopsworks](https://img.shields.io/badge/storage-Hopsworks-00A699)
![License](https://img.shields.io/badge/license-MIT-green)

</div>

---

The `preprocessing` package converts raw Open-Meteo archive and live hourly CSVs into verified, leakage-free datasets across four synchronized variants serving all five model families (`baseline`, `statistical`, `deep`, `gbdt`, and `hybrid`): unscaled tabular (`tab_raw`), train-standardized tabular (`tab_scaled`), 72-hour deep sequence tensors (`seq_*.npz`), and compact time-series (`series_*.parquet`). Every table, plot, and metric below regenerates dynamically from the live dataset snapshot.

Contents

- [Why These Choices Were Made](#why-these-choices-were-made)
  - [Notebooks & Module Architecture](#notebooks--module-architecture)
- [Quick Start (CLI)](#quick-start-cli)
- [Configuration (`config.yaml`) & Generated Artifacts](#configuration-configyaml--generated-artifacts)
- [Data Ingestion, Parity & Physical Cleaning](#data-ingestion-parity--physical-cleaning)
- [Domain Transforms & Base Features](#domain-transforms--base-features)
- [Causal Lags, Horizon Targets & Leakage Guard](#causal-lags-horizon-targets--leakage-guard)
- [Chronological Splits, Scaling & Model Exports](#chronological-splits-scaling--model-exports)
- [Resources](#resources)
- [Data Source and License](#data-source-and-license)
- [Author](#author)

---

## Why These Choices Were Made

| Design Choice | Alternative Considered | Why This Was Chosen |
| --- | --- | --- |
| **Configurable `log1p` & train-fit Yeo-Johnson** alongside raw columns | Single fixed transform or global Yeo-Johnson fit | `log1p` is parameter-free with an exact `expm1` inverse, while train-fit Yeo-Johnson (`time <= train_end`, saved to `yeojohnson_lambdas.json`) pulls continuous skewed features (including `aod`) closer to Gaussian without val/test leakage. `rain_mm` is excluded from Yeo-Johnson because >92% zeros drive `λ ≈ -22.87` and flatten positive rain. Active mode (`--skew-method {log1p,yeojohnson,both}`): `both`. |
| **Retain all flagged spikes** | Rolling-MAD clipping / deletion | Flagged points (<0.5%) are real convective gusts, summer dust storms, and winter smog inversions; clipping destroys extreme-event signal. |
| **Causal 3-hour forward fill** (drop longer gaps) | Linear / spline interpolation | Interpolation uses future observations and leaks across gaps; short causal ffill (`limit=3h`) preserves causality. |
| **Drop weekday & 168h lags** (~145 compact features) | Full 168h lag grid + weekday dummies | MSTL showed weekly seasonality is <5% everywhere; compact diurnal lags (`1..48h`) + `hour x month` interactions reduce overfitting. |
| **48-hour embargo chronological splits** | Random split or contiguous split | Random splits leak temporal autocorrelation; 48h embargo gaps ensure 48h lags and 24h targets never cross split boundaries while every split retains a full Nov–Jan smog season. |
| **Past-only `wind_speed` anomaly + recency weights** | Global detrending or dropping wind | Addresses the multi-year downward wind shift (`-30.1%`) strictly causally without touching future rows. |
| **Four synchronized dataset variants** | Single flat CSV | Trees need unscaled raw values (`tab_raw`), linear models need train-standardized features (`tab_scaled`), LSTMs need gap-free 72h tensors (`seq_*.npz`), and SARIMAX/Prophet need Fourier calendar series (`series_*.parquet`). |

### Notebooks & Module Architecture

| Responsibility | Notebook | Python Module |
| --- | --- | --- |
| Ingestion, UTC `:15` snapping, parity & physical bounds | [preprocess_p1.ipynb](notebooks/preprocess_p1.ipynb) | `preprocessing.stages.ingest` |
| Wind vectors, `log1p` & train-fit Yeo-Johnson, cyclical time & 30d wind anomaly | [preprocess_p2.ipynb](notebooks/preprocess_p2.ipynb) | `preprocessing.stages.features_base` |
| Causal lags, rolling stats, `t+24` targets, leakage & live checks | [preprocess_p3.ipynb](notebooks/preprocess_p3.ipynb) | `preprocessing.stages.features_lag` |
| 48h-gap splits, train-only scalers, live 24h `inference_*.parquet` exports, checks & baselines | [preprocess_p4.ipynb](notebooks/preprocess_p4.ipynb) | `preprocessing.stages.splits` |

---

## Quick Start (CLI)

```bash
uv run atmos preprocess
uv run atmos preprocess --skew-method both
uv run atmos preprocess --skew-method yeojohnson
uv run atmos preprocess --skew-method log1p --log-cols pm25 pm10 co dust
uv run atmos preprocess --fetch-live --push
uv run atmos preprocess --skip-plots --no-readme --norich
```

Logs (including full tracebacks on error) are saved to `log/preprocess.log`.

---

## Configuration (`config.yaml`) & Generated Artifacts

*Generated dynamically on **2026-12-30 05:49 UTC** from the live dataset snapshot.*

### Active `config.yaml` Settings Applied

| Section | Parameter | Active Value |
| --- | --- | --- |
| `time` | `horizon_hours` / `ffill_limit_hours` / `embargo_hours` | `24h` / `3h` / `48h` |
| `time` | `seq_window_hours` / `min_live_context_hours` | `72h` / `72h` |
| `splits` | `train` | `2022-09-01T00:00:00+00:00` -> `2024-08-31T23:00:00+00:00` |
| `splits` | `val` | `2024-09-03T00:00:00+00:00` -> `2025-08-31T23:00:00+00:00` |
| `splits` | `test` | `2025-09-03T00:00:00+00:00` -> `latest` |
| `features` | `skew_method` | `both` (`log1p`, `yeojohnson`, or `both`) |
| `features` | `log1p_cols` (9) | `dust, co, pm10, so2, pm25, no2, wind_speed, wind_gust, rain_mm` |
| `features` | `yeojohnson_cols` (9) | `dust, co, pm10, so2, pm25, no2, aod, wind_speed, wind_gust` |
| `features` | `lags_primary` / `lags_driver` / `lags_compact` | `[1, 2, 3, 6, 12, 24, 48]` / `[1, 24, 48]` / `[24]` |
| `features` | `wind_anom_window_hours` / `recency_half_life_days` | `720h` / `365.0d` |

### Generated Files (`dataset/processed/`)

| File Path | Size (MB) |
| --- | ---: |
| `dataset/processed/baseline_metrics.json` | 0.0 |
| `dataset/processed/clean_hourly.parquet` | 1.28 |
| `dataset/processed/features_base.parquet` | 2.84 |
| `dataset/processed/inference_raw.parquet` | 0.07 |
| `dataset/processed/inference_scaled.parquet` | 0.07 |
| `dataset/processed/inference_seq.npz` | 1.03 |
| `dataset/processed/inference_series.parquet` | 0.01 |
| `dataset/processed/manifest.json` | 0.0 |
| `dataset/processed/parity_report.json` | 0.0 |
| `dataset/processed/scalers.json` | 0.01 |
| `dataset/processed/splits/test/seq_test.npz` | 483.12 |
| `dataset/processed/splits/test/series_test.parquet` | 0.54 |
| `dataset/processed/splits/test/tab_raw_test.parquet` | 3.8 |
| `dataset/processed/splits/test/tab_scaled_test.parquet` | 4.24 |
| `dataset/processed/splits/train/seq_train.npz` | 738.73 |
| `dataset/processed/splits/train/series_train.parquet` | 0.75 |
| `dataset/processed/splits/train/tab_raw_train.parquet` | 5.61 |
| `dataset/processed/splits/train/tab_scaled_train.parquet` | 6.06 |
| `dataset/processed/splits/val/seq_val.npz` | 366.23 |
| `dataset/processed/splits/val/series_val.parquet` | 0.44 |
| `dataset/processed/splits/val/tab_raw_val.parquet` | 2.99 |
| `dataset/processed/splits/val/tab_scaled_val.parquet` | 3.41 |
| `dataset/processed/splits.json` | 0.0 |
| `dataset/processed/tabular_full.parquet` | 11.72 |
| `dataset/processed/yeojohnson_lambdas.json` | 0.0 |

---

## Data Ingestion, Parity & Physical Cleaning

| Metric | Result |
| --- | --- |
| Clean Hourly Shape | `37851` rows × `22` cols |
| Raw / Live Snapped Sub-Hourly Rows | `27` / `18` |
| Overlap Hours / Flagged Columns | `434` / `['wind_deg']` |
| Physical Bound Fixes / Gap-Filled / Long-Gap Dropped | `158` / `0` / `0` |

### Physical Bound Fixes Applied

| Rule | Rows Fixed |
| --- | ---: |
| `aqi_clipped` | 9 |
| `o3_clipped_min` | 4 |
| `uv_zeroed_at_night` | 51 |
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

*Explanation (live snapshot):* Full-timeline overview across `37851` strictly hourly UTC rows (`aqi`, `temp`, `humidity`, `wind_speed`) showing the archive (navy), live tail (orange), `45` snapped sub-hourly row(s) (magenta), and `0` gap-filled hour(s).

![Archive vs Live Comparison](../assets/preprocess/p1_archive_vs_live.png)

*Explanation (live snapshot):* Compares shared weather and air-quality series between archive and live (`overlap_hours=434`, `flagged=['wind_deg']`) to confirm seamless unit, scale, and diurnal continuity into the live horizon.

---

## Domain Transforms & Base Features

### Base Features Preview (`features_base.parquet`, 52 cols)

| time | wind_u | wind_v | pm25_log | pm25_yj | hour_sin | month_cos | aqi_band | wind_speed_anom_30d |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | 
| `2022-08-31 19:00:00` | -0.311 | 1.6 | 4.407 | 5.527 | -0.966 | -0.866 | Unhealthy | 0.0 | 
| `2022-08-31 20:00:00` | -0.491 | 1.607 | 4.327 | 5.404 | -0.866 | -0.866 | Unhealthy | 0.025 | 
| `2022-08-31 21:00:00` | -0.402 | 1.403 | 4.257 | 5.297 | -0.707 | -0.866 | Unhealthy | -0.13 | 
| `2022-08-31 22:00:00` | -0.488 | 1.503 | 4.203 | 5.215 | -0.5 | -0.866 | Unhealthy | -0.007 | 
| `2022-08-31 23:00:00` | 0.488 | 1.701 | 4.174 | 5.172 | -0.259 | -0.866 | Unhealthy | 0.146 | 

### Processed-Dataset Skew Transform Approach (`skew_method = both`)

- **Leakage-free train-only fitting:** Yeo-Johnson lambdas (`λ`) are fit strictly on `time <= 2024-08-31T23:00:00+00:00` (`train` split only) via `scipy.stats.yeojohnson_normmax` and persisted to `dataset/processed/yeojohnson_lambdas.json`. Validation, test, and live inference reuse the exact saved lambdas via a closed-form Polars expression (`yeojohnson_expr`).
- **Zero-inflated exclusion:** `rain_mm` (>92% zeros) is excluded from `yeojohnson_cols` (kept on `log1p` + `raining` flag) because MLE drives `λ ≈ -22.87` and collapses positive rainfall values to a flat ceiling.
- **Downstream model exports:** Every model export (`tab_raw`, `tab_scaled`, `seq_*.npz`) carries raw sensors alongside `_log` and/or `_yj` columns according to `--skew-method {log1p,yeojohnson,both}`: tree ensembles can use raw or `_log`, while linear/ridge/LSTM models benefit from train-fit `_yj` + `StandardScaler` (`tab_scaled`, `seq_*.npz`).

#### Fitted Yeo-Johnson Lambdas (Train-Only Fit) & Skewness Reduction

| Feature | Train-Fit `λ` | Raw Skew | `log1p` Skew | Yeo-Johnson Skew |
| --- | ---: | ---: | ---: | ---: |
| `dust` | -0.1289 | 5.733 | 0.326 | -0.056 |
| `co` | -0.1709 | 3.139 | 0.413 | 0.079 |
| `pm10` | 0.1916 | 2.23 | -0.324 | 0.226 |
| `so2` | -0.1013 | 2.026 | 0.297 | 0.088 |
| `pm25` | 0.0992 | 1.74 | -0.126 | 0.134 |
| `no2` | 0.1514 | 1.456 | -0.423 | -0.13 |
| `aod` | -1.0529 | 1.337 | — | 0.147 |
| `wind_speed` | 0.0567 | 1.186 | -0.098 | -0.035 |
| `wind_gust` | -0.0446 | 1.197 | -0.154 | -0.214 |

![Log1p Histograms](../assets/preprocess/p2_log1p_histograms.png)

*Explanation (live snapshot):* Before-and-after histograms for all `9` skewed variables verify right-tail compression via parameter-free `log1p`, keeping original raw columns intact beside the `_log` copies with zero spike clipping.

![Yeo-Johnson Histograms](../assets/preprocess/p2_yeojohnson_histograms.png)

*Explanation (live snapshot):* Before-and-after histograms for all `9` continuous skewed variables transformed with train-fitted Yeo-Johnson lambdas (`yeojohnson_lambdas.json`), showing near-zero post-transform skewness while keeping raw columns intact and excluding zero-inflated `rain_mm`.

![Wind Vectors](../assets/preprocess/p2_wind_vectors.png)

*Explanation (live snapshot):* Orthogonal wind vector scatter (`wind_u` vs `wind_v` colored by `wind_speed`) confirms smooth radial geometry free of `0°/360°` directional wrap-around discontinuities.

---

## Causal Lags, Horizon Targets & Leakage Guard

### Feature Group Breakdown (`154` Features + `14` Targets)

| Feature Group | Count | Examples |
| --- | ---: | --- |
| Raw cleaned sensors | 21 | `aqi, pm25, temp, humidity, pressure, wind_speed, rain_mm` |
| log1p skew transforms | 9 | `pm25_log, pm10_log, co_log, dust_log, wind_speed_log, rain_mm_log` |
| Yeo-Johnson skew transforms | 9 | `pm25_yj, pm10_yj, co_yj, dust_yj, aod_yj, wind_speed_yj` |
| Wind vectors & 30d anomaly | 3 | `wind_u, wind_v, wind_speed_anom_30d` |
| Cyclical calendar & interactions | 8 | `hour_sin, hour_cos, month_sin, month_cos, hour_sin_x_month_sin` |
| Causal lags (1..48h) | 64 | `aqi_lag_1h, aqi_lag_24h, temp_lag_48h, pm25_lag_24h` |
| Rolling stats & rain recency | 26 | `aqi_roll_mean_24h, aqi_roll_std_24h, rain_mm_roll_sum_24h, hours_since_last_rain` |
| Short-term changes | 14 | `aqi_diff_1h, temp_diff_1h, pressure_diff_3h` |

### Live Prediction-Readiness Gate

| Check | Result |
| --- | --- |
| Latest Issue Time `t` (UTC) | `2026-12-25 21:00:00+00:00` |
| Forecast Target `t+24` (UTC) | `2026-12-26 21:00:00+00:00` |
| Latest Hour Zero Nulls | `PASS` |
| Schema Matches `tab_raw` | `PASS` |
| Continuous >=72h Context | `PASS` |
| Overall Readiness | `PASS` |

![AQI Issue-Time vs 24h Target](../assets/preprocess/p3_aqi_vs_target.png)

*Explanation (live snapshot):* Issue-time `aqi` plotted against `y_aqi` at `t+24` with the `y = x` persistence diagonal; test persistence RMSE is `29.6353` (`R²=0.6251`), highlighting smog build-ups and washouts where models must beat persistence.

![Temperature Issue-Time vs 24h Target](../assets/preprocess/p3_temp_vs_target.png)

*Explanation (live snapshot):* Issue-time `temp` aligns tightly along `y = x` with `y_temp` at `t+24` (test persistence RMSE `1.9515 °C`, `R²=0.9413`), confirming why delta target `yd_temp` isolates synoptic weather shifts cleanly.

![Nulls per Row — Warm-Up & Horizon Tail](../assets/preprocess/p3_row_nulls.png)

*Explanation (live snapshot):* Verifies nulls occur strictly in the first 48 warm-up rows (48-hour lags) and final 24 rows (missing `t+24` targets), leaving zero interior nulls across all `154` features and non-conditional targets.

---

## Chronological Splits, Scaling & Model Exports

| Split | Rows | Nov–Jan Smog Rows | `tab_raw` / `tab_scaled` Cols | `series` Cols | Sequence Shape | UTC Range |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `train` | 17501 | 4416 | 170 / 170 | 35 | `[17430, 72, 154]` | `2022-09-02 19:00:00+00:00` -> `2024-08-31 23:00:00+00:00` |
| `val` | 8712 | 2208 | 170 / 170 | 35 | `[8641, 72, 154]` | `2024-09-03 00:00:00+00:00` -> `2025-08-31 23:00:00+00:00` |
| `test` | 11470 | 3502 | 170 / 170 | 35 | `[11399, 72, 154]` | `2025-09-03 00:00:00+00:00` -> `2026-12-24 21:00:00+00:00` |

Embargo gaps verified: `train -> val = 48h`, `val -> test = 48h`. All 6 hard verification checks (hourly continuity, zero export nulls, identical `tab_raw`/`tab_scaled` columns, train scaler `mean=0/std=1`, exact inverse transforms, and live-vs-history feature parity) passed.

![Chronological Splits](../assets/preprocess/p4_splits.png)

*Explanation (live snapshot):* Chronological `train` (`17501` rows), `val` (`8712` rows), and `test` (`11470` rows) partitions with shaded `48h`/`48h` embargo gaps and Nov–Jan smog seasons confirming full winter coverage in every split.

![Rows per Split per Month](../assets/preprocess/p4_rows_per_month.png)

*Explanation (live snapshot):* Calendar-month row counts verify full 12-month seasonal balance across `train`, `val`, and `test`, updating automatically as new live months accumulate into `test`.

![Per-Split Distribution — AQI vs Wind Speed](../assets/preprocess/p4_split_distributions.png)

*Explanation (live snapshot):* Per-split boxplots compare `aqi` (`train` median `153.0` -> `test` `159.0`, `3.9%`) against `wind_speed` (`train` median `2.09` -> `test` `1.46 m/s`, `-30.1%`), tracking live distribution shift across splits.

### Baseline Metrics (Value-at-`t` Persistence, Original Units)

| Target | Train RMSE | Val RMSE | Test RMSE | Test MAE | Test R² |
| --- | ---: | ---: | ---: | ---: | ---: |
| `y_aqi` | 24.3008 | 38.4258 | 29.6353 | 20.0108 | 0.6251 |
| `y_temp` | 1.9207 | 1.9833 | 1.9515 | 1.337 | 0.9413 |
| `y_humidity` | 10.2221 | 10.5293 | 9.9609 | 7.0423 | 0.7745 |
| `y_uv_index` | 0.5894 | 0.6864 | 0.5091 | 0.1837 | 0.938 |
| `y_wind_speed` | 1.3811 | 1.1557 | 1.0706 | 0.7968 | -0.3816 |
| `y_wind_u` | 2.0736 | 1.665 | 1.5461 | 1.1664 | -0.1326 |
| `y_wind_v` | 1.8115 | 1.4796 | 1.2975 | 0.9402 | -0.3837 |
| `y_raining` | 0.3333 | 0.3124 | 0.3191 | 0.1018 | -0.5786 |
| `y_rain_wet_mm` | 2.7163 | 2.7186 | 2.0586 | 0.9923 | -0.4867 |

![Baseline RMSE by Split](../assets/preprocess/p4_baseline_rmse.png)

*Explanation (live snapshot):* Persistence (`value-at-t`) baseline RMSE across all continuous targets (e.g. test `y_aqi=29.6353`, `y_temp=1.9515`, `y_wind_speed=1.0706`), providing the live original-unit benchmark every trained model must beat.

---

## Resources

- [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api)
- [Open-Meteo Air Quality API](https://open-meteo.com/en/docs/air-quality-api)
- [SciPy Yeo-Johnson Power Transform](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.yeojohnson.html)
- [Hopsworks Feature Store](https://www.hopsworks.ai/)
- [Polars Documentation](https://docs.pola.rs/)

## Data Source and License

Data is sourced from [Open-Meteo](https://open-meteo.com/), licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). Code in this repository is licensed under the [MIT License](../LICENSE).

## Author

Hafiz Muhammad Noor · [GitHub](https://github.com/cmd-HMN) · [Website](https://hafiz-muhammad-noor.site)
