<div align="center">

# AgentWeather EDA Layer

Exploratory data analysis, physical quality audits, temporal diagnostics, stationarity tests, and model readiness synthesis for Lahore hourly weather and AQI data.

![Python](https://img.shields.io/badge/python-3.12+-3776AB?logo=python&logoColor=white)
![Polars](https://img.shields.io/badge/polars-2.1+-CD792C?logo=polars&logoColor=white)
![Plots](https://img.shields.io/badge/plots-19%20charts-11557C)
![Jinja2](https://img.shields.io/badge/docs-Jinja2-B41717?logo=jinja&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

</div>

---

The `eda` package converts the four exploratory notebooks into a reproducible CLI that audits data integrity, distributions, Yeo-Johnson vs `log1p`, seasonality, MSTL variance decomposition, ACF/PACF, ADF/KPSS stationarity, leakage, and multi-year drift, saves all 19 notebook-grade charts to `assets/eda/`, and renders this report dynamically from the current dataset snapshot.

Contents

- [Notebooks & Module Mapping](#notebooks--module-mapping)
- [Quick Start (CLI)](#quick-start-cli)
- [Dataset Overview & Hourly Availability](#dataset-overview--hourly-availability)
- [Physical Bounds & Spike Audit](#physical-bounds--spike-audit)
- [Distributions, Yeo-Johnson vs log1p & Domain Bins](#distributions-yeo-johnson-vs-log1p--domain-bins)
- [Temporal Structure, YoY Smog & MSTL Decomposition](#temporal-structure-yoy-smog--mstl-decomposition)
- [ACF / PACF & Stationarity (ADF / KPSS)](#acf--pacf--stationarity-adf--kpss)
- [Relationships, Leakage Audit & Drift](#relationships-leakage-audit--drift)
- [Operational Target Checks](#operational-target-checks)
- [Dataset Verdict & Model Readiness Recommendations](#dataset-verdict--model-readiness-recommendations)
- [Resources](#resources)
- [Data Source and License](#data-source-and-license)
- [Author](#author)

---

## Notebooks & Module Mapping

| Notebook | Python Modules | Focus |
| --- | --- | --- |
| [eda_p1.ipynb](notebooks/eda_p1.ipynb) | `eda.core.loader`, `eda.analysis.quality` | Nulls, 24h×Day availability heatmap, `:15` timestamps, physical bounds |
| [eda_p2.ipynb](notebooks/eda_p2.ipynb) | `eda.analysis.distributions`, `eda.plots.charts` | Quantiles, Q-Q plots, Yeo-Johnson vs `log1p`, domain bins, rolling-MAD spikes |
| [eda_p3.ipynb](notebooks/eda_p3.ipynb) | `eda.analysis.temporal`, `eda.plots.charts_temporal` | Diurnal/weekly/monthly profiles, seasonal swings, YoY smog, MSTL, ACF/PACF, ADF/KPSS, 30d rolling |
| [eda_p4.ipynb](notebooks/eda_p4.ipynb) | `eda.analysis.relationships`, `eda.plots.charts_rel` | Pearson/Spearman heatmaps, 0–48h lagged cross-corr & heatmap, leakage audit, split & live PSI/KS/model drift (`check_data_drift`, `check_model_drift`), rain & AQI checks |

---

## Quick Start (CLI)

```bash
uv run atmos eda
uv run atmos eda --cols aqi pm25 temp wind_speed
uv run atmos eda --skip-plots --no-readme
```

Logs (including full tracebacks on error) are saved to `log/eda.log`.

---

## Dataset Overview & Hourly Availability

*Generated dynamically on **2026-12-30 05:48 UTC** from the live dataset snapshot.*

| Metric | Value |
| --- | --- |
| Total Hourly Rows | `37851` |
| Columns | `32` |
| Time Range | `2022-09-01 00:00:00` -> `2026-12-24 23:00:00` |
| Missing Columns (raw) | `0` |
| Time Gaps (>1h) | `0` |

![Hourly Timestamp Availability Heatmap](../assets/eda/eda_time_continuity.png)

*Explanation (live snapshot):* Exact 24h × Calendar Day availability heatmap across `37851` rows (`2022-09-01 00:00:00` to `2026-12-24 23:00:00`), showing `0` multi-hour gap(s) and `0` column(s) with nulls. Any missing hour appears as a red cell immediately when re-running `uv run atmos eda`.

---

## Physical Bounds & Spike Audit

| Physical Rule | Rows Flagged |
| --- | ---: |
| `aqi_out_of_range` | 9 |
| `o3_negative` | 4 |
| `uv_nonzero_at_night` | 49 |
| `wind_gust_lt_speed` | 94 |

| Column | Flagged | Share (%) | Isolated |
| --- | ---: | ---: | ---: |
| `pm25` | 44 | 0.116% | 9 |
| `pm10` | 87 | 0.23% | 17 |
| `no2` | 17 | 0.045% | 3 |
| `co` | 115 | 0.304% | 9 |
| `so2` | 50 | 0.132% | 7 |
| `o3` | 222 | 0.587% | 8 |
| `aod` | 180 | 0.476% | 54 |
| `dust` | 157 | 0.415% | 23 |
| `temp` | 0 | 0.0% | 0 |
| `pressure` | 28 | 0.074% | 5 |
| `wind_speed` | 30 | 0.079% | 24 |

![Flagged Spikes Overview](../assets/eda/eda_spikes_overview.png)

*Explanation (live snapshot):* Physical checks found `156` minor row-wise anomalies, and rolling-MAD (`window=25`, `k=8`) flagged at most `0.587%` of rows per column (`0` in `temp`). Because flagged points correspond to real convective gusts, summer dust storms, and winter smog inversions, all spikes are retained.

---

## Distributions, Yeo-Johnson vs log1p & Domain Bins

### Numeric Quantiles & Shape Summary

| Column | Skew | Kurtosis | p1 | p5 | p50 | p95 | p99 | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `aqi` | 0.907 | 2.618 | 72.0 | 87.0 | 155.0 | 243.0 | 295.0 | 538.0 |
| `pm25` | 1.738 | 3.556 | 13.5 | 21.3 | 56.2 | 178.3 | 250.5 | 365.1 |
| `pm10` | 2.228 | 9.323 | 17.6 | 31.1 | 85.2 | 242.1 | 356.7 | 890.3 |
| `no2` | 1.455 | 2.885 | 2.3 | 4.1 | 31.8 | 115.75 | 164.55 | 317.7 |
| `co` | 3.137 | 14.969 | 230.0 | 305.0 | 815.0 | 3452.0 | 6266.0 | 12926.0 |
| `so2` | 2.024 | 5.569 | 5.1 | 6.9 | 14.6 | 42.1 | 61.3 | 109.1 |
| `o3` | 0.602 | -0.736 | 0.0 | 4.0 | 71.0 | 209.0 | 238.0 | 332.0 |
| `dust` | 5.733 | 46.145 | 0.0 | 0.0 | 11.0 | 163.0 | 430.5 | 1306.0 |
| `aod` | 1.339 | 3.012 | 0.12 | 0.18 | 0.52 | 1.24 | 1.67 | 4.38 |
| `temp` | -0.218 | -0.719 | 5.9 | 9.4 | 25.1 | 36.3 | 40.4 | 46.2 |
| `humidity` | -0.419 | -0.717 | 14.0 | 24.0 | 67.0 | 95.0 | 99.0 | 100.0 |
| `pressure` | -0.115 | -1.085 | 994.4 | 997.2 | 1009.7 | 1020.3 | 1022.7 | 1028.6 |
| `wind_speed` | 1.187 | 3.074 | 0.2 | 0.47 | 1.84 | 3.89 | 5.41 | 9.98 |
| `shortwave_rad` | 1.088 | -0.232 | 0.0 | 0.0 | 0.0 | 733.4 | 839.5 | 920.3 |

![Raw Numerical Feature Distributions](../assets/eda/eda_numeric_distributions.png)

*Explanation (live snapshot):* Raw histograms contrast bounded near-symmetric weather variables (`temp`, `humidity`, `pressure`) against heavily right-skewed air-quality and precipitation distributions (`aqi` median = `155.0`).

![Normal Q-Q Plots](../assets/eda/eda_qq_plots.png)

*Explanation (live snapshot):* Normal Q-Q plots confirm severe upper-tail curvature in pollutants and wind speed, justifying selective skew transforms rather than transforming symmetric weather columns.

### Yeo-Johnson vs `log1p` Comparison

| Column | Skew Before | YJ Lambda | Skew After YJ | Skew After `log1p` |
| --- | ---: | ---: | ---: | ---: |
| `dust` | 5.733 | -0.0982 | 0.032 | 0.326 |
| `co` | 3.137 | -0.2027 | 0.012 | 0.411 |
| `pm10` | 2.228 | 0.1135 | 0.022 | -0.325 |
| `so2` | 2.024 | -0.1506 | -0.025 | 0.297 |
| `pm25` | 1.738 | 0.0483 | 0.008 | -0.125 |
| `no2` | 1.455 | 0.1959 | -0.048 | -0.423 |
| `wind_speed` | 1.187 | 0.0881 | 0.001 | -0.097 |
| `wind_gust` | 1.197 | 0.1204 | 0.003 | -0.156 |
| `rain_mm` | 14.451 | -23.867 | 3.294 | 7.552 |
| `aod` | 1.339 | -1.2815 | 0.049 | 0.664 |

![Skewed Distributions — Raw vs Yeo-Johnson vs log1p](../assets/eda/eda_distributions_yj_log1p.png)

*Explanation (live snapshot):* Both Yeo-Johnson and `log1p` compress heavy right tails, and most skewed pollutants/wind variables have fitted Yeo-Johnson `lambda` near `0` (where Yeo-Johnson converges to `log1p`). **`log1p` is chosen for preprocessing** because it has zero fitted parameters (no train/val leakage or drift on live data), an exact `expm1` inverse, and avoids collapsing zero-inflated `rain_mm` (extreme negative `lambda`).

### AQI Band Distribution

| Band | Hours | Share (%) |
| --- | ---: | ---: |
| Unhealthy | 16470 | 43.51% |
| USG | 11457 | 30.27% |
| Very Unhealthy | 4905 | 12.96% |
| Moderate | 4689 | 12.39% |
| Hazardous | 286 | 0.76% |
| Good | 44 | 0.12% |

![Domain-Binned Categorical Distributions](../assets/eda/eda_categorical_bins.png)

*Explanation (live snapshot):* Dominant EPA AQI band is `Unhealthy` (`43.51%`; median AQI = `155.0`), while wet hours (`>= 0.1 mm`) occur on only `7.29%` of the timeline.

---

## Temporal Structure, YoY Smog & MSTL Decomposition

| Column | Hour Min | Hour Max | Weekday Spread (%) | Month Min | Month Max |
| --- | --- | --- | ---: | --- | --- |
| `aqi` | 00h (152.0) | 18h (172.0) | 1.3% | M04 (103.0) | M01 (221.0) |
| `pm25` | 15h (39.9) | 23h (72.4) | 6.0% | M04 (32.0) | M01 (133.8) |
| `pm10` | 15h (64.7) | 23h (102.4) | 2.9% | M04 (53.0) | M01 (167.6) |
| `no2` | 13h (5.3) | 21h (76.9) | 7.2% | M05 (18.4) | M01 (58.3) |
| `temp` | 06h (19.9) | 14h (30.6) | 1.2% | M01 (10.5) | M06 (32.5) |
| `humidity` | 15h (44.0) | 06h (85.0) | 1.5% | M05 (37.0) | M01 (87.0) |
| `pressure` | 16h (1008.0) | 10h (1011.6) | 0.1% | M07 (999.0) | M01 (1018.8) |

![Air Quality Temporal Profiles](../assets/eda/eda_temporal_aq.png)

*Explanation (live snapshot):* Combustion pollutants peak overnight and trough in afternoon mixing while `o3` mirrors them; weekday spread stays low (max `7.2%`), whereas monthly curves separate winter smog from summer dust/ozone.

![Weather Temporal Profiles](../assets/eda/eda_temporal_weather.png)

*Explanation (live snapshot):* Weather variables show clean diurnal temperature/humidity opposition, a semidiurnal pressure tide, near-zero weekday variation, and strong monsoon/winter seasonality.

![Seasonal Daily Profiles](../assets/eda/eda_seasonal_daily.png)

*Explanation (live snapshot):* Diurnal amplitude and peak-hour phase shift dramatically across Winter, Spring, Summer, and Autumn, requiring `hour x month` interaction terms.

### Year-over-Year Smog Seasons (Oct–Feb AQI)

| Season | Hours | Median AQI | p90 AQI |
| --- | ---: | ---: | ---: |
| `2022-23` | 3624 | 181.0 | 261.0 |
| `2023-24` | 3648 | 172.0 | 235.0 |
| `2024-25` | 3624 | 174.0 | 253.0 |
| `2025-26` | 3624 | 181.0 | 248.0 |
| `2026-27` | 2067 | 169.0 | 251.0 |

![Year-over-Year Smog Comparison](../assets/eda/eda_yoy_smog.png)

*Explanation (live snapshot):* Across `5` Oct–Feb smog seasons, `aqi` and `pm25` stay consistent across years while `co` and `wind_speed` show multi-year level shifts worth monitoring during split design.

### MSTL Variance Attribution (24h Daily + 168h Weekly)

| column | trend_share_% | daily_24h_share_% | weekly_168h_share_% | seasonality_total_% | residual_share_% | trend_vs_obs_% | seas_vs_obs_% | resid_vs_obs_% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `aqi` | 68.48 | 5.78 | 2.53 | 8.31 | 23.21 | 63.67 | 7.4 | 21.58 |
| `pm25` | 60.07 | 14.77 | 2.69 | 17.46 | 22.47 | 57.83 | 14.84 | 21.63 |
| `pm10` | 45.6 | 11.48 | 3.95 | 15.44 | 38.96 | 43.07 | 13.31 | 36.8 |
| `no2` | 27.74 | 42.46 | 3.25 | 45.71 | 26.55 | 27.75 | 42.3 | 26.56 |
| `co` | 47.76 | 21.82 | 3.14 | 24.96 | 27.28 | 47.4 | 21.61 | 27.07 |
| `so2` | 52.06 | 11.11 | 3.97 | 15.08 | 32.86 | 51.46 | 13.13 | 32.48 |
| `o3` | 9.69 | 78.42 | 1.38 | 79.8 | 10.52 | 9.82 | 78.0 | 10.66 |
| `dust` | 42.43 | 6.8 | 4.63 | 11.43 | 46.14 | 40.4 | 10.03 | 43.93 |
| `aod` | 55.36 | 2.81 | 3.56 | 6.37 | 38.28 | 50.39 | 5.33 | 34.85 |

![MSTL Multi-Seasonal Decomposition](../assets/eda/eda_mstl_components.png)

*Explanation (live snapshot):* MSTL confirms weekly (168h) seasonality is negligible everywhere (max `4.63%`), justifying dropping weekday features and 168-hour lags. `o3` and `no2` are diurnal-dominated, `aqi`/`pm25`/`aod` are trend-dominated, and `dust`/`pm10` are residual/weather-event dominated.

---

## ACF / PACF & Stationarity (ADF / KPSS)

### Autocorrelation & PACF Harmonic Summary

| Column | ACF 1h | ACF 24h | ACF 48h | ACF 168h | First ACF < 0.2 | Sig 24h PACF Lags |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `aqi` | 0.991 | 0.802 | 0.66 | 0.495 | None | `[24, 48, 72, 96, 120, 144, 168]` |
| `pm25` | 0.98 | 0.803 | 0.696 | 0.548 | None | `[24, 48, 72, 96, 120, 144, 168]` |
| `o3` | 0.949 | 0.913 | 0.879 | 0.845 | 6 | `[24, 48, 72, 96, 120, 144, 168]` |
| `temp` | 0.988 | 0.972 | 0.955 | 0.91 | None | `[24, 48, 72]` |
| `wind_speed` | 0.792 | 0.33 | 0.204 | 0.18 | 30 | `[24, 48, 72, 96, 120, 144]` |

![Autocorrelation (ACF) & Partial Autocorrelation (PACF)](../assets/eda/eda_acf_pacf.png)

*Explanation (live snapshot):* Side-by-side 1–168h ACF and PACF plots with 24-hour harmonics marked confirm high 1-hour persistence, strong 24h/48h PACF spikes, pure 24h oscillation on `o3`, and short memory on `wind_speed`, directly setting our compact lag set (`1, 2, 3, 6, 12, 24, 48h`).

### Stationarity Tests (ADF & KPSS) — Air Quality

| Column | Series | ADF Stat | ADF p | KPSS Stat | KPSS p | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `aqi` | `raw` | -11.31 | 0.0 | 0.447 | 0.057 | `stationary` |
| `aqi` | `deseasonalized` | -10.063 | 0.0 | 0.444 | 0.058 | `stationary` |
| `pm25` | `raw` | -9.652 | 0.0 | 0.472 | 0.0481 | `cycle_or_trend_stationary` |
| `pm25` | `deseasonalized` | -9.157 | 0.0 | 0.46 | 0.0514 | `stationary` |
| `pm10` | `raw` | -13.522 | 0.0 | 0.985 | 0.01 | `cycle_or_trend_stationary` |
| `pm10` | `deseasonalized` | -12.634 | 0.0 | 0.977 | 0.01 | `cycle_or_trend_stationary` |
| `no2` | `raw` | -12.563 | 0.0 | 2.391 | 0.01 | `cycle_or_trend_stationary` |
| `no2` | `deseasonalized` | -11.571 | 0.0 | 2.057 | 0.01 | `cycle_or_trend_stationary` |
| `co` | `raw` | -10.256 | 0.0 | 3.069 | 0.01 | `cycle_or_trend_stationary` |
| `co` | `deseasonalized` | -9.577 | 0.0 | 2.929 | 0.01 | `cycle_or_trend_stationary` |
| `so2` | `raw` | -11.237 | 0.0 | 2.22 | 0.01 | `cycle_or_trend_stationary` |
| `so2` | `deseasonalized` | -10.815 | 0.0 | 2.204 | 0.01 | `cycle_or_trend_stationary` |
| `o3` | `raw` | -9.397 | 0.0 | 2.081 | 0.01 | `cycle_or_trend_stationary` |
| `o3` | `deseasonalized` | -9.176 | 0.0 | 1.331 | 0.01 | `cycle_or_trend_stationary` |
| `dust` | `raw` | -14.84 | 0.0 | 1.765 | 0.01 | `cycle_or_trend_stationary` |
| `dust` | `deseasonalized` | -13.65 | 0.0 | 1.757 | 0.01 | `cycle_or_trend_stationary` |
| `aod` | `raw` | -13.718 | 0.0 | 0.233 | 0.1 | `stationary` |
| `aod` | `deseasonalized` | -12.462 | 0.0 | 0.232 | 0.1 | `stationary` |

![30-Day Rolling Mean & Std — Air Quality](../assets/eda/eda_rolling_aq.png)

*Explanation (live snapshot):* All air-quality series reject a unit root (`ADF p = 0.0`, no first-differencing needed) while failing KPSS due to the 365-day annual cycle and strong seasonal heteroscedasticity (winter PM2.5 / summer dust variance surges).

### Stationarity Tests (ADF & KPSS) — Weather

| Column | Series | ADF Stat | ADF p | KPSS Stat | KPSS p | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `temp` | `raw` | -3.826 | 0.0027 | 1.11 | 0.01 | `cycle_or_trend_stationary` |
| `humidity` | `raw` | -8.256 | 0.0 | 0.351 | 0.0984 | `stationary` |
| `pressure` | `raw` | -4.729 | 0.0001 | 0.677 | 0.0156 | `cycle_or_trend_stationary` |
| `wind_speed` | `raw` | -17.025 | 0.0 | 6.651 | 0.01 | `cycle_or_trend_stationary` |
| `shortwave_rad` | `raw` | -8.249 | 0.0 | 0.432 | 0.0633 | `stationary` |

![30-Day Rolling Mean & Std — Weather](../assets/eda/eda_rolling_weather.png)

*Explanation (live snapshot):* Weather variables are cycle-stationary (`ADF p < 0.005`, no differencing needed); `temp`, `humidity`, `pressure`, and `shortwave_rad` repeat steady annual envelopes while `wind_speed` shows the highest KPSS stat due to a multi-year downward step.

---

## Relationships, Leakage Audit & Drift

### Near-Duplicate Pairs (`|r| >= 0.95`)

| Column A | Column B | Pearson `r` |
| --- | --- | ---: |
| `pressure` | `surface_pressure` | 0.9981 |
| `weather_code` | `raining` | 0.9856 |
| `uv_index` | `uv_clear_sky` | 0.9737 |
| `temp` | `feels_like` | 0.9724 |
| `shortwave_rad` | `direct_rad` | 0.9707 |

![Pearson and Spearman Correlation Matrices](../assets/eda/eda_corr_heatmaps.png)

*Explanation (live snapshot):* Side-by-side Pearson and Spearman matrices flag `5` near-duplicate pair(s) (`|r| >= 0.95`) that are removed in preprocessing to avoid collinearity and formula leakage.

![Lagged Cross-Correlation vs AQI](../assets/eda/eda_lagged_corr.png)

*Explanation (live snapshot):* 0–48h lagged cross-correlations quantify which meteorological drivers lead `aqi` and at which lag hours.

![Lagged Cross-Correlation Heatmap vs AQI](../assets/eda/eda_lag_heatmap.png)

*Explanation (live snapshot):* Full 3-hour-stepped 0–48h lead-lag heatmap against `aqi`, showing how driver correlations evolve across the 24-hour forecast horizon.

### Same-Timestamp Leakage Audit (Hard Ban at `t+24`)

| Target | Banned Same-Time Features | Reason | Enforcement Rule |
| --- | --- | --- | --- |
| `aqi` | `pm25, pm10, no2, co, so2, o3, dust, aod` | US AQI is directly computed from pollutant concentrations | Allowed at <= t; banned at t+24 |
| `temp` | `feels_like, dew_point` | Formula clones of temperature and humidity | feels_like dropped; dew_point <= t only |
| `humidity` | `feels_like, dew_point` | Thermodynamic functions of relative humidity | feels_like dropped; dew_point <= t only |
| `uv_index` | `uv_clear_sky, shortwave_rad` | Clear-sky UV and solar irradiance directly scale UV | uv_clear_sky dropped; shortwave_rad <= t only |
| `wind_speed` | `wind_gust, feels_like` | Wind gust bounds speed; apparent temp uses wind chill | feels_like dropped; wind_gust <= t only |
| `raining` | `rain_mm, weather_code, rain_prob` | raining is defined as rain_mm >= 0.1; weather_code encodes rain | weather_code & rain_prob dropped; rain_mm <= t only |
| `rain_mm` | `raining, weather_code, rain_prob` | Direct binary/categorical encoding of precipitation | weather_code & rain_prob dropped; raining <= t only |

![Same-Timestamp Leakage Matrix](../assets/eda/eda_leakage_matrix.png)

*Explanation (live snapshot):* Every red cell (`1`) denotes a target–feature pair banned at `t+24`. Only causal lags (`<= t`) are allowed, enforced programmatically via `assert_no_leakage()`.

### Chronological Split Drift (PSI / KS)

| Column | PSI (Val) | PSI (Test) | KS (Test) | Status |
| --- | ---: | ---: | ---: | --- |
| `aqi` | 0.0814 | 0.0253 | 0.0482 | OK |
| `temp` | 0.087 | 0.0521 | 0.0968 | OK |
| `rain_mm` | 0.0 | 0.0 | 0.0174 | OK |
| `raining` | 0.0 | 0.0 | 0.0159 | OK |
| `humidity` | 0.049 | 0.0191 | 0.0454 | OK |
| `uv_index` | 0.0039 | 0.0044 | 0.0285 | OK |
| `wind_speed` | 0.1134 | 0.2019 | 0.2024 | DRIFT |
| `wind_deg` | 0.04 | 0.0162 | 0.0486 | OK |

---

## Operational Target Checks

### Monthly Rain Frequency (`>= 0.1 mm`)

| Month | Wet Hours (%) | Median Wet Intensity (mm/h) |
| --- | ---: | ---: |
| M01 | 3.56% | 0.3 |
| M02 | 4.5% | 0.3 |
| M03 | 6.65% | 0.4 |
| M04 | 4.17% | 0.35 |
| M05 | 2.96% | 0.3 |
| M06 | 6.15% | 0.3 |
| M07 | 22.45% | 0.3 |
| M08 | 23.76% | 0.2 |
| M09 | 9.39% | 0.2 |
| M10 | 3.41% | 0.3 |
| M11 | 1.74% | 0.5 |
| M12 | 1.32% | 0.2 |

![Operational Checks — Rain Seasonality & 24h AQI Movement](../assets/eda/eda_operational_checks.png)

*Explanation (live snapshot):* Rain rate swings from `1.32%` (M12) to `23.76%` (M08, overall `7.29%`), while median 24-hour AQI movement is `14.0` points.

---

## Dataset Verdict & Model Readiness Recommendations

### Overall Dataset Verdict
- **Data Quality:** **High.** Continuous hourly ERA5/CAMS archive (`37851` rows, `0` gap(s), `156` minor row-wise bound fixes). Ready for production forecasting once `:15` live timestamps are snapped to UTC hours.
- **Drift Verdict:** Seven of eight targets are stable across years; flagged/watch drift column(s): `wind_speed (PSI=0.2019)`. Mitigate with a past-only 30-day rolling anomaly and causal exponential recency weights on `train`.

### Recommended Split & Feature Policy
- **Chronological Split (48h embargo gaps):** `train` (`2022-09`–`2024-08`, 2 winters), `val` (`2024-09`–`2025-08`, 1 winter), `test` (`2025-09`–end, 1+ winter) so every partition contains a Nov–Jan smog season and zero 48h lags/24h targets leak across boundaries.
- **Features to Keep:** 21 cleaned raw sensors + `wind_u`/`wind_v` + `log1p` copies of 9 skewed vars + cyclical `hour`/`month` + `hour x month` interactions + causal 30d `wind_speed` anomaly + compact lags (`1, 2, 3, 6, 12, 24, 48h`), rolling means (`6, 24h`), rolling std (`24h`), 1h diffs, 3h pressure diff, rain rolling sums (`6, 24h`), and `hours_since_last_rain` (total ~145 features).
- **Features to Drop:** `location`, `lat`, `lon`, `surface_pressure`, `feels_like`, `uv_clear_sky`, `direct_rad`, `diffuse_rad`, `weather_code`, `is_day`, `rain_prob`, weekday features, and 168-hour lags.

### Model-Family Readiness Matrix

| Model Family | Models | Dataset Export | Key EDA-Driven Setup |
| --- | --- | --- | --- |
| **Classical Tree ML** | Random Forest, LightGBM, XGBoost | `tab_raw_*.parquet` | Unscaled raw + `_log` + lags; retain all real spikes; use `wind_recency_weight` for wind targets |
| **Linear / Regularized** | Ridge, ElasticNet | `tab_scaled_*.parquet` | Train-only standardized features + `log1p` + `hour x month` interactions; hurdle rain (`y_raining` + `y_rain_wet`) |
| **Deep Learning** | LSTM / Temporal CNN | `seq_*.npz` `(n, 72, 145)` | 72-hour continuous windows (never crossing gaps); train-scaled targets; Huber/MAE loss for extreme smog/dust |
| **Statistical Time Series** | SARIMAX, Prophet | `series_*.parquet` | `d=0, D=0` (ADF `p < 0.005`), `s=24` (weekly < 5%), Fourier daily + annual harmonics, exogenous weather lags `<= t` |

---

## Resources

- [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api)
- [Open-Meteo Air Quality API](https://open-meteo.com/en/docs/air-quality-api)
- [US EPA Air Quality Index (AQI) Technical Assistance](https://www.airnow.gov/aqi/aqi-basics/)
- [Statsmodels MSTL & Stationarity Tests](https://www.statsmodels.org/stable/tsa.html)
- [Polars Documentation](https://docs.pola.rs/)

## Data Source and License

Data is sourced from [Open-Meteo](https://open-meteo.com/), licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). Code in this repository is licensed under the [MIT License](../LICENSE).

## Author

Hafiz Muhammad Noor · [GitHub](https://github.com/cmd-HMN) · [Website](https://hafiz-muhammad-noor.site)
