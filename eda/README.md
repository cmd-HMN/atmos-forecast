<div align="center">

# AgentWeather EDA Layer

Exploratory data analysis, physical quality audits, temporal diagnostics, and drift checks for Lahore hourly weather and AQI data.

![Python](https://img.shields.io/badge/python-3.12+-3776AB?logo=python&logoColor=white)
![Polars](https://img.shields.io/badge/polars-2.1+-CD792C?logo=polars&logoColor=white)
![Matplotlib](https://img.shields.io/badge/plots-18%20charts-11557C)
![Jinja2](https://img.shields.io/badge/docs-Jinja2-B41717?logo=jinja&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

</div>

---

The `eda` package converts the four exploratory notebooks into a reproducible CLI that audits data integrity, distributions, seasonality, correlations, and multi-year drift, saves all 18 notebook-grade visual diagnostics to `assets/eda/`, and renders this report dynamically from the current dataset snapshot.

Contents

- [Why This EDA Matters](#why-this-eda-matters)
  - [Notebooks & Module Mapping](#notebooks--module-mapping)
  - [Design Reasoning](#design-reasoning)
- [Quick Start (CLI)](#quick-start-cli)
- [Dataset Overview & Continuity](#dataset-overview--continuity)
- [Physical Bounds & Spike Audit](#physical-bounds--spike-audit)
- [Distributions, Skewness & Domain Bins](#distributions-skewness--domain-bins)
- [Temporal Structure, Seasonality & Stationarity](#temporal-structure-seasonality--stationarity)
- [Relationships, Lead-Lag Drivers & Operational Checks](#relationships-lead-lag-drivers--operational-checks)

---

## Why This EDA Matters

### Notebooks & Module Mapping

| Stage | Notebook | Module | Focus |
| --- | --- | --- | --- |
| Part 1 | [eda_p1.ipynb](notebooks/eda_p1.ipynb) | `eda.core.loader`, `eda.analysis.quality` | Nulls, hourly continuity, `:15` sub-hourly timestamps, physical bounds |
| Part 2 | [eda_p2.ipynb](notebooks/eda_p2.ipynb) | `eda.analysis.distributions`, `eda.plots.charts` | Raw distributions, Q-Q plots, `log1p` skew, domain bins, rolling-MAD spikes |
| Part 3 | [eda_p3.ipynb](notebooks/eda_p3.ipynb) | `eda.analysis.temporal`, `eda.plots.charts_temporal` | Diurnal/weekly/monthly profiles, seasonal daily swings, YoY smog, ACF, 30d rolling stability |
| Part 4 | [eda_p4.ipynb](notebooks/eda_p4.ipynb) | `eda.analysis.relationships`, `eda.plots.charts_rel` | Pearson/Spearman matrices, 0–48h lagged cross-corr & heatmap, leakage matrix, PSI/KS drift, operational checks |

### Design Reasoning

- **Retain all flagged spikes:** On the current snapshot, rolling-MAD flags at most `0.57%` per variable (`0` in `temp`); inspection confirms these are real storm gusts, dust storms, and winter smog inversions rather than sensor errors.
- **Prefer `log1p` over Yeo-Johnson:** `log1p` is parameter-free, prevents train/test leakage, and has an exact `expm1` inverse while compressing right-skewed pollutant and wind tails.
- **Drop weekday and 168-hour lags:** Maximum weekday median spread across audited columns is `8.4%`, while diurnal (24h) and seasonal (`hour x month`) cycles dominate.
- **Track live drift & rain sparsity:** Current drift watch/flag columns are `wind_speed (PSI=0.2081)`, and overall rain frequency is `7.36%`, motivating causal recency weights and a 2-stage rain hurdle target.

---

## Quick Start (CLI)

```bash
uv run eda
uv run eda --cols aqi pm25 temp wind_speed
uv run eda --skip-plots --no-readme
```

Logs (including full tracebacks on error) are saved to `log/eda.log`.

---

## Dataset Overview & Continuity

*Generated dynamically on **2026-12-05 16:58 UTC** from the live dataset snapshot.*

| Metric | Value |
| --- | --- |
| Total Hourly Rows | `37360` |
| Columns | `32` |
| Time Range | `2022-09-01 00:00:00` -> `2026-12-04 23:15:00` |
| Missing Columns (raw) | `0` |
| Time Gaps (>1h) | `0` |

![Daily Hourly Coverage & Continuity](../assets/eda/eda_time_continuity.png)

*Explanation (live snapshot):* Across `37360` merged rows (`2022-09-01 00:00:00` to `2026-12-04 23:15:00`), daily coverage stays anchored at 24 hours/day with `0` interior multi-hour gap(s) and `0` raw column(s) containing nulls. Any future drop below 24h/day immediately surfaces here when re-running `uv run eda`.

---

## Physical Bounds & Spike Audit

| Physical Rule | Rows Flagged |
| --- | ---: |
| `aqi_out_of_range` | 9 |
| `o3_negative` | 4 |
| `uv_nonzero_at_night` | 41 |
| `wind_gust_lt_speed` | 94 |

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

![Flagged Spikes Overview](../assets/eda/eda_spikes_overview.png)

*Explanation (live snapshot):* Physical checks found `148` total rule violation(s), and rolling-MAD (`window=25`, `k=8`) flagged at most `0.57%` of rows per column (`0` in `temp`). Because flagged points align with real convective gusts, dust storms, and winter smog inversions, all values are retained rather than clipped.

---

## Distributions, Skewness & Domain Bins

![Raw Numerical Feature Distributions](../assets/eda/eda_numeric_distributions.png)

*Explanation (live snapshot):* Raw histograms across all `32` dataset metrics show bounded near-symmetric weather variables (`temp`, `humidity`, `pressure`) contrasted against heavily right-skewed air-quality and precipitation distributions (`aqi` median = `155.0`).

![Normal Q-Q Plots](../assets/eda/eda_qq_plots.png)

*Explanation (live snapshot):* Normal Q-Q plots highlight strong upper-tail curvature in pollutants (`pm25`, `pm10`, `co`, `dust`) and `wind_speed`, confirming why `log1p` is applied selectively to skewed columns rather than uniformly across all features.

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

![Skewed Distributions — Raw vs log1p](../assets/eda/eda_distributions_log1p.png)

*Explanation (live snapshot):* Parameter-free `log1p` compresses heavy right tails across all `10` skewed variables without fitting parameters on future data, while original raw columns stay beside the `_log` copies for tree models.

![Domain-Binned Categorical Distributions](../assets/eda/eda_categorical_bins.png)

*Explanation (live snapshot):* The largest EPA AQI band in the current snapshot is `Unhealthy` (`43.1%` of all hours; overall AQI median = `155.0`), while wet hours (`>= 0.1 mm`) account for only `7.36%` of the timeline.

---

## Temporal Structure, Seasonality & Stationarity

| Column | Hour Min | Hour Max | Weekday Spread (%) | Month Min | Month Max |
| --- | --- | --- | ---: | --- | --- |
| `aqi` | 00h (152.0) | 18h (172.0) | 1.9% | M04 (103.0) | M01 (221.0) |
| `pm25` | 15h (39.8) | 22h (72.2) | 6.3% | M04 (32.0) | M01 (133.8) |
| `pm10` | 15h (64.7) | 23h (102.2) | 3.5% | M04 (53.0) | M01 (167.6) |
| `no2` | 13h (5.2) | 21h (77.0) | 8.4% | M05 (18.4) | M12 (60.6) |
| `temp` | 06h (20.1) | 14h (30.8) | 0.8% | M01 (10.5) | M06 (32.5) |
| `humidity` | 15h (44.0) | 06h (85.0) | 3.0% | M05 (37.0) | M01 (87.0) |
| `pressure` | 16h (1008.0) | 10h (1011.4) | 0.0% | M07 (999.0) | M01 (1018.8) |

![Air Quality Temporal Profiles](../assets/eda/eda_temporal_aq.png)

*Explanation (live snapshot):* Diurnal profiles show combustion pollutants peaking overnight and troughing in afternoon mixing while `o3` follows the opposite photochemical cycle; weekday spread remains low (max `8.4%`), whereas monthly curves separate winter smog from summer dust/ozone.

![Weather Temporal Profiles](../assets/eda/eda_temporal_weather.png)

*Explanation (live snapshot):* Weather variables exhibit clean diurnal temperature/humidity opposition, a semidiurnal pressure tide, near-zero weekday variation, and strong monsoon/winter seasonality that directly governs pollutant dispersion.

![Seasonal Daily Profiles](../assets/eda/eda_seasonal_daily.png)

*Explanation (live snapshot):* Splitting diurnal curves by meteorological season shows both amplitude and peak-hour phase shifting sharply between Winter (DJF), Spring (MAM), Summer (JJA), and Autumn (SON), justifying explicit `hour x month` interaction features.

![Year-over-Year Smog Comparison](../assets/eda/eda_yoy_smog.png)

*Explanation (live snapshot):* Across all `5` Oct–Feb smog seasons in the current dataset, comparing calendar-month medians and 72-hour rolling smog trajectories tracks whether incoming years match historical winter severity or exhibit new level shifts.

![Autocorrelation (ACF 1–168h)](../assets/eda/eda_acf_correlogram.png)

*Explanation (live snapshot):* 1–168h ACF correlograms with 24-hour harmonics marked quantify short-range persistence and daily periodicity across `aqi`, `pm25`, `o3`, `temp`, and `wind_speed`, guiding our compact lag set (`1, 2, 3, 6, 12, 24, 48h`).

![30-Day Rolling Mean & Std — Air Quality](../assets/eda/eda_rolling_aq.png)

*Explanation (live snapshot):* Thirty-day rolling mean and standard deviation curves for air quality capture seasonal heteroscedasticity (variance rising sharply during winter smog and summer dust peaks) and expose any multi-year baseline shifts as new months arrive.

![30-Day Rolling Mean & Std — Weather](../assets/eda/eda_rolling_weather.png)

*Explanation (live snapshot):* Thirty-day rolling weather stability tracks whether `temp`, `humidity`, `pressure`, `wind_speed`, and `shortwave_rad` maintain consistent annual envelopes across years; current drift flags: `wind_speed (PSI=0.2081)`.

### Lag Autocorrelation

| Column | ACF 1h | ACF 24h | ACF 48h | ACF 168h |
| --- | ---: | ---: | ---: | ---: |
| `aqi` | 0.992 | 0.807 | 0.664 | 0.497 |
| `pm25` | 0.98 | 0.811 | 0.707 | 0.558 |
| `o3` | 0.949 | 0.914 | 0.88 | 0.849 |
| `temp` | 0.988 | 0.972 | 0.955 | 0.911 |
| `wind_speed` | 0.791 | 0.329 | 0.203 | 0.177 |

---

## Relationships, Lead-Lag Drivers & Operational Checks

### Near-Duplicate Pairs (`|r| >= 0.95`)

| Column A | Column B | Pearson `r` |
| --- | --- | ---: |
| `lat` | `lon` | -1.0 |
| `pressure` | `surface_pressure` | 0.9981 |
| `weather_code` | `raining` | 0.9919 |
| `uv_index` | `uv_clear_sky` | 0.9739 |
| `temp` | `feels_like` | 0.9719 |
| `shortwave_rad` | `direct_rad` | 0.9707 |

![Pearson and Spearman Correlation Matrices](../assets/eda/eda_corr_heatmaps.png)

*Explanation (live snapshot):* Side-by-side Pearson and Spearman matrices identify `6` near-duplicate pair(s) with `|r| >= 0.95`, guiding redundant column removal (`surface_pressure`, `feels_like`, `uv_clear_sky`, `direct_rad`, `diffuse_rad`) before modeling.

![Lagged Cross-Correlation vs AQI](../assets/eda/eda_lagged_corr.png)

*Explanation (live snapshot):* 0–48h lagged cross-correlations quantify how meteorological drivers (`wind_speed`, `humidity`, `pressure`, `temp`, `rain_mm`, `cloud_cover`) lead `aqi` across diurnal cycles, ranking the strongest lead lag per driver.

![Lagged Cross-Correlation Heatmap vs AQI](../assets/eda/eda_lag_heatmap.png)

*Explanation (live snapshot):* The 3-hour-stepped lead-lag heatmap visualizes the full 0–48h driver-to-AQI correlation surface in one view, highlighting which weather features strengthen or invert sign over a 24-hour forecast horizon.

![Same-Timestamp Leakage Matrix](../assets/eda/eda_leakage_matrix.png)

*Explanation (live snapshot):* The leakage audit matrix documents every same-timestamp target–feature pair banned at `t+24` (formula clones and target-derived columns), enforced programmatically by `assert_no_leakage()` during preprocessing.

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

![Operational Checks — Rain Seasonality & 24h AQI Movement](../assets/eda/eda_operational_checks.png)

*Explanation (live snapshot):* Monthly rain frequency ranges from `1.11%` (month `12`) up to `23.76%` (month `8`, overall `7.36%`), while median 24-hour AQI movement is `14.0` points—setting the live operational volatility benchmark.
