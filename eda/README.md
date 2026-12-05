<div align="center">

# AgentWeather EDA Layer

Exploratory data analysis, physical quality audits, temporal diagnostics, and drift checks for Lahore hourly weather and AQI data.

![Python](https://img.shields.io/badge/python-3.12+-3776AB?logo=python&logoColor=white)
![Polars](https://img.shields.io/badge/polars-2.1+-CD792C?logo=polars&logoColor=white)
![Matplotlib](https://img.shields.io/badge/plots-5%20charts-11557C)
![Jinja2](https://img.shields.io/badge/docs-Jinja2-B41717?logo=jinja&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

</div>

---

The `eda` package converts the four exploratory notebooks into a reproducible CLI that audits data integrity, distributions, seasonality, correlations, and multi-year drift, saves visual diagnostics to `assets/eda/`, and renders this report automatically.

Contents

- [Why This EDA Matters](#why-this-eda-matters)
  - [Notebooks & Module Mapping](#notebooks--module-mapping)
  - [Design Reasoning](#design-reasoning)
- [Quick Start (CLI)](#quick-start-cli)
- [Dataset Overview](#dataset-overview)
- [Physical Bounds & Spike Audit](#physical-bounds--spike-audit)
  - [Rolling-MAD Spike Summary](#rolling-mad-spike-summary)
- [Distributions & Skewness](#distributions--skewness)
  - [AQI Category Distribution](#aqi-category-distribution)
- [Temporal Structure & Autocorrelation](#temporal-structure--autocorrelation)
  - [Lag Autocorrelation](#lag-autocorrelation)
- [Relationships & Drift (PSI / KS)](#relationships--drift-psi--ks)
  - [Near-Duplicate Pairs](#near-duplicate-pairs)
  - [Chronological Split Drift](#chronological-split-drift)

---

## Why This EDA Matters

### Notebooks & Module Mapping

| Stage | Notebook | Module | Focus |
| --- | --- | --- | --- |
| Part 1 | [eda_p1.ipynb](notebooks/eda_p1.ipynb) | `eda.core.loader`, `eda.analysis.quality` | Nulls, hourly continuity, `:15` sub-hourly timestamps, physical bounds |
| Part 2 | [eda_p2.ipynb](notebooks/eda_p2.ipynb) | `eda.analysis.distributions`, `eda.analysis.quality` | Skewness (`log1p` vs Yeo-Johnson), AQI bands, rolling-MAD spike audit |
| Part 3 | [eda_p3.ipynb](notebooks/eda_p3.ipynb) | `eda.analysis.temporal` | Diurnal/weekly/monthly profiles, YoY smog, MSTL variance, ACF/PACF |
| Part 4 | [eda_p4.ipynb](notebooks/eda_p4.ipynb) | `eda.analysis.relationships` | Correlations, near-duplicates, leakage audit, chronological PSI/KS drift |

### Design Reasoning

- **Retain all flagged spikes:** Rolling-MAD flags under 0.5% of rows; manual inspection confirms they are real convective gusts, summer dust storms, and winter smog inversions rather than sensor corruption.
- **Prefer `log1p` over Yeo-Johnson:** Eight of nine skewed columns have Yeo-Johnson `lambda ≈ 0`; `log1p` is parameter-free, prevents train/test leakage, and has an exact `expm1` inverse.
- **Drop weekday and 168-hour lags:** Weekly seasonality accounts for under 5% of variance across pollutants, while diurnal (24h) and seasonal (`hour x month`) cycles dominate.
- **Handle `wind_speed` regime drift and rain sparsity:** `wind_speed` shows a multi-year downward shift (highest PSI/KPSS), motivating causal recency weights and a 30-day rolling anomaly; rain occurs on ~7% of hours, motivating a 2-stage hurdle target (`y_raining` + `log1p(rain_mm)`).

---

## Quick Start (CLI)

```bash
uv run eda
uv run eda --cols aqi pm25 temp wind_speed
uv run eda --skip-plots --no-readme
```

Logs (including full tracebacks on error) are saved to `log/eda.log`.

---

## Dataset Overview

*Generated automatically on **2026-12-05 16:32 UTC**.*

| Metric | Value |
| --- | --- |
| Total Hourly Rows | `37360` |
| Columns | `32` |
| Time Range | `2022-09-01 00:00:00` -> `2026-12-04 23:15:00` |
| Missing Columns (raw) | `0` |
| Time Gaps (>1h) | `0` |

---

## Physical Bounds & Spike Audit

| Physical Rule | Rows Flagged |
| --- | ---: |
| `aqi_out_of_range` | 9 |
| `o3_negative` | 4 |
| `uv_nonzero_at_night` | 41 |
| `wind_gust_lt_speed` | 94 |

### Rolling-MAD Spike Summary

| Column | Flagged | Share (%) | Isolated |
| --- | ---: | ---: | ---: |
| `pm25` | 44 | 0.118% | 9 |
| `pm10` | 87 | 0.233% | 17 |
| `no2` | 17 | 0.046% | 3 |
| `co` | 115 | 0.308% | 9 |
| `so2` | 50 | 0.134% | 7 |
| `o3` | 213 | 0.57% | 8 |
| `aod` | 178 | 0.476% | 52 |
| `dust` | 150 | 0.401% | 23 |
| `temp` | 0 | 0.0% | 0 |
| `pressure` | 28 | 0.075% | 5 |
| `wind_speed` | 30 | 0.08% | 24 |

![Flagged Spikes Overview](../assets/eda/spikes_overview.png)

---

## Distributions & Skewness

| Column | Skew Before | Skew After `log1p` |
| --- | ---: | ---: |
| `rain_mm` | 14.357 | 7.503 |
| `dust` | 5.699 | 0.323 |
| `co` | 3.152 | 0.421 |
| `pm10` | 2.231 | -0.327 |
| `so2` | 2.002 | 0.298 |
| `pm25` | 1.725 | -0.125 |
| `no2` | 1.457 | -0.417 |
| `aod` | 1.347 | 0.666 |
| `wind_speed` | 1.18 | -0.103 |
| `wind_gust` | 1.19 | -0.159 |

![Skewed Distributions](../assets/eda/distributions_log1p.png)

### AQI Category Distribution

| Band | Hours | Share (%) |
| --- | ---: | ---: |
| Unhealthy | 16104 | 43.1% |
| USG | 11419 | 30.56% |
| Very Unhealthy | 4838 | 12.95% |
| Moderate | 4689 | 12.55% |
| Hazardous | 266 | 0.71% |
| Good | 44 | 0.12% |

---

## Temporal Structure & Autocorrelation

| Column | Hour Min | Hour Max | Weekday Spread (%) | Month Min | Month Max |
| --- | --- | --- | ---: | --- | --- |
| `aqi` | 06h (152.0) | 18h (172.0) | 1.9% | M04 (103.0) | M01 (221.0) |
| `pm25` | 15h (39.8) | 22h (72.2) | 6.3% | M04 (32.0) | M01 (133.8) |
| `pm10` | 15h (64.7) | 23h (102.2) | 3.5% | M04 (53.0) | M01 (167.6) |
| `no2` | 13h (5.2) | 21h (77.0) | 8.4% | M05 (18.4) | M12 (60.6) |
| `temp` | 06h (20.1) | 14h (30.8) | 0.8% | M01 (10.5) | M06 (32.5) |
| `humidity` | 15h (44.0) | 06h (85.0) | 3.0% | M05 (37.0) | M01 (87.0) |
| `pressure` | 16h (1008.0) | 10h (1011.4) | 0.0% | M07 (999.0) | M01 (1018.8) |

### Lag Autocorrelation

| Column | ACF 1h | ACF 24h | ACF 48h | ACF 168h |
| --- | ---: | ---: | ---: | ---: |
| `aqi` | 0.992 | 0.807 | 0.664 | 0.497 |
| `pm25` | 0.98 | 0.811 | 0.707 | 0.558 |
| `o3` | 0.949 | 0.914 | 0.88 | 0.849 |
| `temp` | 0.988 | 0.972 | 0.955 | 0.911 |
| `wind_speed` | 0.791 | 0.329 | 0.203 | 0.177 |

![Temporal Profiles](../assets/eda/temporal_profiles.png)

![Year-over-Year Monthly AQI](../assets/eda/yoy_smog.png)

---

## Relationships & Drift (PSI / KS)

### Near-Duplicate Pairs

| Column A | Column B | Pearson `r` |
| --- | --- | ---: |
| `lat` | `lon` | -1.0 |
| `pressure` | `surface_pressure` | 0.9981 |
| `weather_code` | `raining` | 0.9919 |
| `uv_index` | `uv_clear_sky` | 0.9739 |
| `temp` | `feels_like` | 0.9719 |
| `shortwave_rad` | `direct_rad` | 0.9707 |

### Chronological Split Drift

| Column | PSI (Val) | PSI (Test) | KS (Test) | Status |
| --- | ---: | ---: | ---: | --- |
| `aqi` | 0.0809 | 0.0317 | 0.0511 | OK |
| `temp` | 0.0617 | 0.055 | 0.0981 | OK |
| `rain_mm` | 0.0 | 0.0 | 0.0161 | OK |
| `raining` | 0.0 | 0.0 | 0.016 | OK |
| `humidity` | 0.0464 | 0.0167 | 0.0471 | OK |
| `uv_index` | 0.004 | 0.0038 | 0.0254 | OK |
| `wind_speed` | 0.1126 | 0.2081 | 0.2035 | DRIFT |
| `wind_deg` | 0.0434 | 0.0227 | 0.0513 | OK |

![Correlation Matrix](../assets/eda/correlation_heatmap.png)
