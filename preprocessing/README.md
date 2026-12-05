<div align="center">

# AgentWeather Preprocessing Layer

Leakage-free, 4-stage feature engineering and multi-model dataset export pipeline for 24-hour weather and AQI forecasting.

![Python](https://img.shields.io/badge/python-3.12+-3776AB?logo=python&logoColor=white)
![Polars](https://img.shields.io/badge/polars-2.1+-CD792C?logo=polars&logoColor=white)
![Plots](https://img.shields.io/badge/plots-11%20charts-11557C)
![Horizon](https://img.shields.io/badge/horizon-24h-1b9e77)
![Embargo](https://img.shields.io/badge/split%20gap-48h-d95f02)
![Hopsworks](https://img.shields.io/badge/storage-Hopsworks-00A699)
![License](https://img.shields.io/badge/license-MIT-green)

</div>

---

The `preprocessing` package transforms raw archive and live Open-Meteo CSVs into verified, leakage-free datasets ready for tree models (`tab_raw`), linear models (`tab_scaled`), 72-hour LSTM sequences (`seq_*.npz`), and statistical time-series models (`series_*.parquet`). All figures and explanations below regenerate dynamically from the current dataset snapshot.

Contents

- [Pipeline Design & Reasoning](#pipeline-design--reasoning)
  - [Notebooks & Stage Modules](#notebooks--stage-modules)
  - [Why Each Decision Was Made](#why-each-decision-was-made)
- [Quick Start (CLI)](#quick-start-cli)
- [Pipeline Summary](#pipeline-summary)
- [Stage P1 — Archive vs Live Parity & Clean Hourly Grid](#stage-p1--archive-vs-live-parity--clean-hourly-grid)
- [Stage P2 — Skew Transforms & Wind Vectors](#stage-p2--skew-transforms--wind-vectors)
- [Stage P3 — Causal Lags, Targets & Warm-Up Bounds](#stage-p3--causal-lags-targets--warm-up-bounds)
- [Stage P4 — Chronological Splits, Drift & Baseline Metrics](#stage-p4--chronological-splits-drift--baseline-metrics)

---

## Pipeline Design & Reasoning

### Notebooks & Stage Modules

| Stage | Notebook | Module | Output Artifact |
| --- | --- | --- | --- |
| P1 | [preprocess_p1.ipynb](notebooks/preprocess_p1.ipynb) | `preprocessing.stages.ingest` | `clean_hourly.parquet`, `parity_report.json`, `manifest.json` |
| P2 | [preprocess_p2.ipynb](notebooks/preprocess_p2.ipynb) | `preprocessing.stages.features_base` | `features_base.parquet` |
| P3 | [preprocess_p3.ipynb](notebooks/preprocess_p3.ipynb) | `preprocessing.stages.features_lag` | `tabular_full.parquet`, updated `manifest.json` |
| P4 | [preprocess_p4.ipynb](notebooks/preprocess_p4.ipynb) | `preprocessing.stages.splits` | `splits/{train,val,test}/{tab_raw,tab_scaled,seq,series}`, `scalers.json`, `splits.json`, `baseline_metrics.json` |

### Why Each Decision Was Made

- **UTC `:15` snapping (`snap_to_hour`):** Floors Open-Meteo 15-minute live timestamps to UTC hours and retains the latest observation per hour (`16` raw, `3` live snapped in this run).
- **Causal 3-hour forward fill & row-wise physical clipping:** Applies `149` row-wise physical fixes and fills `0` short-gap row(s) strictly causally while dropping `0` long-gap row(s).
- **Raw + `log1p` side-by-side without spike clipping:** Applies parameter-free `log1p` to `9` skewed variables while preserving raw columns and extreme weather/smog events.
- **Perturbation leakage guard (`assert_no_leakage`):** Verifies zero of `145` features react to future perturbations while all `14` forward targets respond.
- **48-hour embargo splits & train-only scalers:** Enforces `48h` (`train -> val`) and `48h` (`val -> test`) gaps with scalers fit strictly on `train`.
- **Past-only `wind_speed` recency weights & 30d anomaly:** Accounts for live wind-regime drift (`train` median `2.09` vs `test` `1.47 m/s`, `-29.7%`).

---

## Quick Start (CLI)

```bash
uv run preprocess
uv run preprocess --stage p2 --log-cols pm25 pm10 co dust
uv run preprocess --fetch-live --push
uv run preprocess --skip-plots --no-readme
```

Logs (including full tracebacks on error) are saved to `log/preprocess.log`.

---

## Pipeline Summary

*Generated dynamically on **2026-12-05 16:58 UTC** from the live dataset snapshot.*

| Metric | Value |
| --- | --- |
| Stage Executed | `all` |
| Clean Hourly Rows | `37365` |
| Feature Columns | `145` |
| Target Columns | `14` |
| Live Readiness | `True` (`t=2026-12-05 15:00:00+00:00` -> `t+24=2026-12-06 15:00:00+00:00`) |
| Hopsworks Pushed | `0` file(s) |

---

## Stage P1 — Archive vs Live Parity & Clean Hourly Grid

| Check | Result |
| --- | --- |
| Raw Snapped Sub-Hourly Rows | `16` |
| Live Snapped Sub-Hourly Rows | `3` |
| Overlap Hours | `0` |
| Flagged Columns | `[]` |

![Clean Hourly Overview](../assets/preprocess/p1_overview.png)

*Explanation (live snapshot):* Full-timeline overview across `37365` strictly hourly UTC rows (`aqi`, `temp`, `humidity`, `wind_speed`) showing the archive (navy), live tail (orange), `19` snapped sub-hourly row(s) (magenta), and `0` gap-filled hour(s).

![Archive vs Live Comparison](../assets/preprocess/p1_archive_vs_live.png)

*Explanation (live snapshot):* Compares shared weather and air-quality series between archive and live (`overlap_hours=0`, `flagged=[]`) to confirm seamless unit, scale, and diurnal continuity into the live horizon.

---

## Stage P2 — Skew Transforms & Wind Vectors

![Log1p Histograms](../assets/preprocess/p2_log1p_histograms.png)

*Explanation (live snapshot):* Before-and-after histograms for all `9` skewed variables verify right-tail compression via parameter-free `log1p`, keeping original raw columns intact beside the `_log` copies with zero spike clipping.

![Wind Vectors](../assets/preprocess/p2_wind_vectors.png)

*Explanation (live snapshot):* Orthogonal wind vector scatter (`wind_u` vs `wind_v` colored by `wind_speed`) confirms smooth radial geometry free of `0°/360°` directional wrap-around discontinuities.

---

## Stage P3 — Causal Lags, Targets & Warm-Up Bounds

![AQI Issue-Time vs 24h Target](../assets/preprocess/p3_aqi_vs_target.png)

*Explanation (live snapshot):* Issue-time `aqi` plotted against `y_aqi` at `t+24` with the `y = x` persistence diagonal; test persistence RMSE is `28.4526` (`R²=0.6462`), highlighting smog build-ups and washouts where models must beat persistence.

![Temperature Issue-Time vs 24h Target](../assets/preprocess/p3_temp_vs_target.png)

*Explanation (live snapshot):* Issue-time `temp` aligns tightly along `y = x` with `y_temp` at `t+24` (test persistence RMSE `1.9735 °C`, `R²=0.9378`), confirming why delta target `yd_temp` isolates synoptic weather shifts cleanly.

![Nulls per Row — Warm-Up & Horizon Tail](../assets/preprocess/p3_row_nulls.png)

*Explanation (live snapshot):* Verifies nulls occur strictly in the first 48 warm-up rows (48-hour lags) and final 24 rows (missing `t+24` targets), leaving zero interior nulls across all `145` features and non-conditional targets.

---

## Stage P4 — Chronological Splits, Drift & Baseline Metrics

| Split | Rows | Nov–Jan Smog Rows | Sequence Shape | UTC Range |
| --- | ---: | ---: | --- | --- |
| `train` | 17501 | 4416 | `[17430, 72, 145]` | `2022-09-02 19:00:00+00:00` -> `2024-08-31 23:00:00+00:00` |
| `val` | 8712 | 2208 | `[8641, 72, 145]` | `2024-09-03 00:00:00+00:00` -> `2025-08-31 23:00:00+00:00` |
| `test` | 10984 | 3016 | `[10913, 72, 145]` | `2025-09-03 00:00:00+00:00` -> `2026-12-04 15:00:00+00:00` |

Embargo gaps verified: `train -> val = 48h`, `val -> test = 48h`.

![Chronological Splits](../assets/preprocess/p4_splits.png)

*Explanation (live snapshot):* Chronological `train` (`17501` rows), `val` (`8712` rows), and `test` (`10984` rows) partitions with shaded `48h`/`48h` embargo gaps and Nov–Jan smog seasons confirming full winter coverage in every split.

![Rows per Split per Month](../assets/preprocess/p4_rows_per_month.png)

*Explanation (live snapshot):* Calendar-month row counts verify full 12-month seasonal balance across `train`, `val`, and `test`, updating automatically as new live months accumulate into `test`.

![Per-Split Distribution — AQI vs Wind Speed](../assets/preprocess/p4_split_distributions.png)

*Explanation (live snapshot):* Per-split boxplots compare `aqi` (`train` median `153.0` -> `test` `158.0`, `3.3%`) against `wind_speed` (`train` median `2.09` -> `test` `1.47 m/s`, `-29.7%`), tracking live distribution shift across splits.

### Baseline Metrics (Value-at-`t` Persistence, Original Units)

| Target | Train RMSE | Val RMSE | Test RMSE | Test MAE | Test R² |
| --- | ---: | ---: | ---: | ---: | ---: |
| `y_aqi` | 24.3008 | 38.4258 | 28.4526 | 19.5029 | 0.6462 |
| `y_temp` | 1.9207 | 1.9833 | 1.9735 | 1.351 | 0.9378 |
| `y_humidity` | 10.2221 | 10.5293 | 9.9858 | 7.0545 | 0.7751 |
| `y_uv_index` | 0.5894 | 0.6864 | 0.5165 | 0.1878 | 0.9379 |
| `y_wind_speed` | 1.3811 | 1.1557 | 1.0793 | 0.8022 | -0.3742 |
| `y_wind_u` | 2.0736 | 1.665 | 1.5492 | 1.1662 | -0.1215 |
| `y_wind_v` | 1.8115 | 1.4796 | 1.3089 | 0.9476 | -0.3897 |
| `y_raining` | 0.3333 | 0.3124 | 0.3223 | 0.1039 | -0.5728 |
| `y_rain_wet_mm` | 2.7163 | 2.7186 | 2.0767 | 1.0068 | -0.4913 |

![Baseline RMSE by Split](../assets/preprocess/p4_baseline_rmse.png)

*Explanation (live snapshot):* Persistence (`value-at-t`) baseline RMSE across all continuous targets (e.g. test `y_aqi=28.4526`, `y_temp=1.9735`, `y_wind_speed=1.0793`), providing the live original-unit benchmark every trained model must beat.
