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

*Generated dynamically on **2026-12-06 03:21 UTC** from the live dataset snapshot.*

| Metric | Value |
| --- | --- |
| Total Hourly Rows | `37387` |
| Columns | `32` |
| Time Range | `2022-09-01 00:00:00` -> `2026-12-05 23:45:00` |
| Missing Columns (raw) | `0` |
| Time Gaps (>1h) | `0` |

![Hourly Timestamp Availability Heatmap](../assets/eda/eda_time_continuity.png)

*Explanation (live snapshot):* Exact 24h × Calendar Day availability heatmap across `37387` rows (`2022-09-01 00:00:00` to `2026-12-05 23:45:00`), showing `0` multi-hour gap(s) and `0` column(s) with nulls. Any missing hour appears as a red cell immediately when re-running `uv run atmos eda`.

---

## Physical Bounds & Spike Audit

| Physical Rule | Rows Flagged |
| --- | ---: |
| `aqi_out_of_range` | 9 |
| `o3_negative` | 4 |
| `uv_nonzero_at_night` | 42 |
| `wind_gust_lt_speed` | 94 |

| Column | Flagged | Share (%) | Isolated |
| --- | ---: | ---: | ---: |
| `pm25` | 44 | 0.118% | 9 |
| `pm10` | 87 | 0.233% | 17 |
| `no2` | 17 | 0.045% | 3 |
| `co` | 115 | 0.308% | 9 |
| `so2` | 50 | 0.134% | 7 |
| `o3` | 213 | 0.57% | 8 |
| `aod` | 178 | 0.476% | 52 |
| `dust` | 150 | 0.401% | 23 |
| `temp` | 0 | 0.0% | 0 |
| `pressure` | 28 | 0.075% | 5 |
| `wind_speed` | 30 | 0.08% | 24 |

![Flagged Spikes Overview](../assets/eda/eda_spikes_overview.png)

*Explanation (live snapshot):* Physical checks found `149` minor row-wise anomalies, and rolling-MAD (`window=25`, `k=8`) flagged at most `0.57%` of rows per column (`0` in `temp`). Because flagged points correspond to real convective gusts, summer dust storms, and winter smog inversions, all spikes are retained.

---

## Distributions, Yeo-Johnson vs log1p & Domain Bins

### Numeric Quantiles & Shape Summary

| Column | Skew | Kurtosis | p1 | p5 | p50 | p95 | p99 | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `aqi` | 0.889 | 2.512 | 72.0 | 87.0 | 155.0 | 243.0 | 294.0 | 538.0 |
| `pm25` | 1.724 | 3.437 | 13.4 | 21.2 | 56.0 | 177.4 | 249.6 | 365.1 |
| `pm10` | 2.232 | 9.38 | 17.5 | 31.1 | 85.2 | 242.1 | 355.8 | 890.3 |
| `no2` | 1.458 | 2.887 | 2.3 | 4.1 | 31.7 | 115.9 | 165.1 | 317.7 |
| `co` | 3.153 | 15.086 | 230.0 | 304.0 | 806.0 | 3447.0 | 6306.0 | 12926.0 |
| `so2` | 2.001 | 5.378 | 5.1 | 6.8 | 14.5 | 41.8 | 60.5 | 109.1 |
| `o3` | 0.596 | -0.745 | 0.0 | 4.0 | 71.0 | 210.0 | 238.0 | 332.0 |
| `dust` | 5.701 | 45.614 | 0.0 | 1.0 | 11.0 | 164.0 | 437.0 | 1306.0 |
| `aod` | 1.345 | 3.072 | 0.12 | 0.18 | 0.52 | 1.24 | 1.67 | 4.38 |
| `temp` | -0.241 | -0.684 | 5.8 | 9.4 | 25.2 | 36.3 | 40.4 | 46.2 |
| `humidity` | -0.408 | -0.73 | 14.0 | 24.0 | 67.0 | 95.0 | 99.0 | 100.0 |
| `pressure` | -0.094 | -1.079 | 994.4 | 997.2 | 1009.5 | 1020.3 | 1022.7 | 1028.6 |
| `wind_speed` | 1.18 | 3.043 | 0.2 | 0.47 | 1.84 | 3.89 | 5.41 | 9.98 |
| `shortwave_rad` | 1.081 | -0.254 | 0.0 | 0.0 | 0.0 | 734.5 | 840.3 | 920.3 |

![Raw Numerical Feature Distributions](../assets/eda/eda_numeric_distributions.png)

*Explanation (live snapshot):* Raw histograms contrast bounded near-symmetric weather variables (`temp`, `humidity`, `pressure`) against heavily right-skewed air-quality and precipitation distributions (`aqi` median = `155.0`).

![Normal Q-Q Plots](../assets/eda/eda_qq_plots.png)

*Explanation (live snapshot):* Normal Q-Q plots confirm severe upper-tail curvature in pollutants and wind speed, justifying selective skew transforms rather than transforming symmetric weather columns.

### Yeo-Johnson vs `log1p` Comparison

| Column | Skew Before | YJ Lambda | Skew After YJ | Skew After `log1p` |
| --- | ---: | ---: | ---: | ---: |
| `rain_mm` | 14.363 | -23.5822 | 3.28 | 7.506 |
| `dust` | 5.701 | -0.0976 | 0.032 | 0.324 |
| `co` | 3.153 | -0.2072 | 0.012 | 0.421 |
| `pm10` | 2.232 | 0.1142 | 0.022 | -0.328 |
| `so2` | 2.001 | -0.1507 | -0.025 | 0.297 |
| `pm25` | 1.724 | 0.0485 | 0.008 | -0.126 |
| `no2` | 1.458 | 0.1933 | -0.048 | -0.417 |
| `aod` | 1.345 | -1.2756 | 0.047 | 0.664 |
| `wind_speed` | 1.18 | 0.0926 | 0.001 | -0.102 |
| `wind_gust` | 1.191 | 0.1223 | 0.003 | -0.159 |

![Skewed Distributions — Raw vs Yeo-Johnson vs log1p](../assets/eda/eda_distributions_yj_log1p.png)

*Explanation (live snapshot):* Both Yeo-Johnson and `log1p` compress heavy right tails, and most skewed pollutants/wind variables have fitted Yeo-Johnson `lambda` near `0` (where Yeo-Johnson converges to `log1p`). **`log1p` is chosen for preprocessing** because it has zero fitted parameters (no train/val leakage or drift on live data), an exact `expm1` inverse, and avoids collapsing zero-inflated `rain_mm` (extreme negative `lambda`).

### AQI Band Distribution

| Band | Hours | Share (%) |
| --- | ---: | ---: |
| Unhealthy | 16107 | 43.08% |
| USG | 11419 | 30.54% |
| Very Unhealthy | 4862 | 13.0% |
| Moderate | 4689 | 12.54% |
| Hazardous | 266 | 0.71% |
| Good | 44 | 0.12% |

![Domain-Binned Categorical Distributions](../assets/eda/eda_categorical_bins.png)

*Explanation (live snapshot):* Dominant EPA AQI band is `Unhealthy` (`43.08%`; median AQI = `155.0`), while wet hours (`>= 0.1 mm`) occur on only `7.36%` of the timeline.

---

## Temporal Structure, YoY Smog & MSTL Decomposition

| Column | Hour Min | Hour Max | Weekday Spread (%) | Month Min | Month Max |
| --- | --- | --- | ---: | --- | --- |
| `aqi` | 06h (152.0) | 18h (172.0) | 1.9% | M04 (103.0) | M01 (221.0) |
| `pm25` | 15h (39.8) | 22h (72.2) | 6.3% | M04 (32.0) | M01 (133.8) |
| `pm10` | 15h (64.7) | 23h (102.2) | 3.5% | M04 (53.0) | M01 (167.6) |
| `no2` | 13h (5.2) | 21h (77.0) | 8.1% | M05 (18.4) | M12 (60.0) |
| `temp` | 06h (20.1) | 14h (30.8) | 0.8% | M01 (10.5) | M06 (32.5) |
| `humidity` | 15h (44.0) | 06h (85.0) | 3.0% | M05 (37.0) | M01 (87.0) |
| `pressure` | 16h (1008.0) | 09h (1011.5) | 0.0% | M07 (999.0) | M01 (1018.8) |

![Air Quality Temporal Profiles](../assets/eda/eda_temporal_aq.png)

*Explanation (live snapshot):* Combustion pollutants peak overnight and trough in afternoon mixing while `o3` mirrors them; weekday spread stays low (max `8.1%`), whereas monthly curves separate winter smog from summer dust/ozone.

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
| `2026-27` | 1603 | 169.0 | 256.0 |

![Year-over-Year Smog Comparison](../assets/eda/eda_yoy_smog.png)

*Explanation (live snapshot):* Across `5` Oct–Feb smog seasons, `aqi` and `pm25` stay consistent across years while `co` and `wind_speed` show multi-year level shifts worth monitoring during split design.

### MSTL Variance Attribution (24h Daily + 168h Weekly)

| column | trend_share_% | daily_24h_share_% | weekly_168h_share_% | seasonality_total_% | residual_share_% | trend_vs_obs_% | seas_vs_obs_% | resid_vs_obs_% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `aqi` | 68.7 | 5.85 | 2.47 | 8.32 | 22.98 | 64.09 | 7.43 | 21.43 |
| `pm25` | 59.44 | 15.8 | 3.03 | 18.83 | 21.73 | 58.1 | 15.98 | 21.24 |
| `pm10` | 45.26 | 11.97 | 4.13 | 16.1 | 38.64 | 43.1 | 13.83 | 36.8 |
| `no2` | 27.61 | 42.96 | 3.53 | 46.49 | 25.9 | 27.9 | 43.33 | 26.17 |
| `co` | 48.11 | 22.23 | 2.95 | 25.18 | 26.71 | 47.66 | 21.68 | 26.46 |
| `so2` | 52.66 | 11.36 | 3.58 | 14.94 | 32.41 | 52.24 | 12.74 | 32.15 |
| `o3` | 9.4 | 78.65 | 1.88 | 80.53 | 10.07 | 9.64 | 80.09 | 10.33 |
| `dust` | 42.38 | 6.81 | 4.62 | 11.43 | 46.19 | 40.34 | 10.03 | 43.97 |
| `aod` | 55.46 | 2.87 | 3.3 | 6.17 | 38.36 | 50.38 | 5.14 | 34.85 |

![MSTL Multi-Seasonal Decomposition](../assets/eda/eda_mstl_components.png)

*Explanation (live snapshot):* MSTL confirms weekly (168h) seasonality is negligible everywhere (max `4.62%`), justifying dropping weekday features and 168-hour lags. `o3` and `no2` are diurnal-dominated, `aqi`/`pm25`/`aod` are trend-dominated, and `dust`/`pm10` are residual/weather-event dominated.

---

## ACF / PACF & Stationarity (ADF / KPSS)

### Autocorrelation & PACF Harmonic Summary

| Column | ACF 1h | ACF 24h | ACF 48h | ACF 168h | First ACF < 0.2 | Sig 24h PACF Lags |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `aqi` | 0.992 | 0.808 | 0.667 | 0.498 | None | `[24, 48, 72, 96, 120, 144, 168]` |
| `pm25` | 0.98 | 0.811 | 0.708 | 0.559 | None | `[24, 48, 72, 96, 120, 144, 168]` |
| `o3` | 0.949 | 0.914 | 0.88 | 0.849 | 6 | `[24, 48, 72, 96, 120, 144, 168]` |
| `temp` | 0.988 | 0.972 | 0.955 | 0.911 | None | `[24, 48, 72]` |
| `wind_speed` | 0.791 | 0.329 | 0.204 | 0.177 | 30 | `[24, 48, 72, 96, 120, 144]` |

![Autocorrelation (ACF) & Partial Autocorrelation (PACF)](../assets/eda/eda_acf_pacf.png)

*Explanation (live snapshot):* Side-by-side 1–168h ACF and PACF plots with 24-hour harmonics marked confirm high 1-hour persistence, strong 24h/48h PACF spikes, pure 24h oscillation on `o3`, and short memory on `wind_speed`, directly setting our compact lag set (`1, 2, 3, 6, 12, 24, 48h`).

### Stationarity Tests (ADF & KPSS) — Air Quality

| Column | Series | ADF Stat | ADF p | KPSS Stat | KPSS p | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `aqi` | `raw` | -11.577 | 0.0 | 0.429 | 0.0645 | `stationary` |
| `aqi` | `deseasonalized` | -10.322 | 0.0 | 0.428 | 0.0649 | `stationary` |
| `pm25` | `raw` | -9.873 | 0.0 | 0.476 | 0.047 | `cycle_or_trend_stationary` |
| `pm25` | `deseasonalized` | -9.404 | 0.0 | 0.465 | 0.0495 | `cycle_or_trend_stationary` |
| `pm10` | `raw` | -13.398 | 0.0 | 1.016 | 0.01 | `cycle_or_trend_stationary` |
| `pm10` | `deseasonalized` | -12.521 | 0.0 | 1.007 | 0.01 | `cycle_or_trend_stationary` |
| `no2` | `raw` | -12.455 | 0.0 | 2.485 | 0.01 | `cycle_or_trend_stationary` |
| `no2` | `deseasonalized` | -11.401 | 0.0 | 2.116 | 0.01 | `cycle_or_trend_stationary` |
| `co` | `raw` | -10.118 | 0.0 | 3.223 | 0.01 | `cycle_or_trend_stationary` |
| `co` | `deseasonalized` | -9.343 | 0.0 | 3.074 | 0.01 | `cycle_or_trend_stationary` |
| `so2` | `raw` | -11.327 | 0.0 | 2.421 | 0.01 | `cycle_or_trend_stationary` |
| `so2` | `deseasonalized` | -10.623 | 0.0 | 2.395 | 0.01 | `cycle_or_trend_stationary` |
| `o3` | `raw` | -9.334 | 0.0 | 2.492 | 0.01 | `cycle_or_trend_stationary` |
| `o3` | `deseasonalized` | -8.944 | 0.0 | 1.652 | 0.01 | `cycle_or_trend_stationary` |
| `dust` | `raw` | -14.755 | 0.0 | 1.89 | 0.01 | `cycle_or_trend_stationary` |
| `dust` | `deseasonalized` | -13.569 | 0.0 | 1.881 | 0.01 | `cycle_or_trend_stationary` |
| `aod` | `raw` | -13.723 | 0.0 | 0.225 | 0.1 | `stationary` |
| `aod` | `deseasonalized` | -12.441 | 0.0 | 0.226 | 0.1 | `stationary` |

![30-Day Rolling Mean & Std — Air Quality](../assets/eda/eda_rolling_aq.png)

*Explanation (live snapshot):* All air-quality series reject a unit root (`ADF p = 0.0`, no first-differencing needed) while failing KPSS due to the 365-day annual cycle and strong seasonal heteroscedasticity (winter PM2.5 / summer dust variance surges).

### Stationarity Tests (ADF & KPSS) — Weather

| Column | Series | ADF Stat | ADF p | KPSS Stat | KPSS p | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `temp` | `raw` | -3.86 | 0.0023 | 1.418 | 0.01 | `cycle_or_trend_stationary` |
| `humidity` | `raw` | -8.193 | 0.0 | 0.391 | 0.0812 | `stationary` |
| `pressure` | `raw` | -4.744 | 0.0001 | 0.76 | 0.01 | `cycle_or_trend_stationary` |
| `wind_speed` | `raw` | -16.97 | 0.0 | 6.294 | 0.01 | `cycle_or_trend_stationary` |
| `shortwave_rad` | `raw` | -8.178 | 0.0 | 0.533 | 0.0341 | `cycle_or_trend_stationary` |

![30-Day Rolling Mean & Std — Weather](../assets/eda/eda_rolling_weather.png)

*Explanation (live snapshot):* Weather variables are cycle-stationary (`ADF p < 0.005`, no differencing needed); `temp`, `humidity`, `pressure`, and `shortwave_rad` repeat steady annual envelopes while `wind_speed` shows the highest KPSS stat due to a multi-year downward step.

---

## Relationships, Leakage Audit & Drift

### Near-Duplicate Pairs (`|r| >= 0.95`)

| Column A | Column B | Pearson `r` |
| --- | --- | ---: |
| `pressure` | `surface_pressure` | 0.9981 |
| `weather_code` | `raining` | 0.9904 |
| `uv_index` | `uv_clear_sky` | 0.9739 |
| `temp` | `feels_like` | 0.972 |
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
| `aqi` | 0.0787 | 0.0308 | 0.0511 | OK |
| `temp` | 0.0629 | 0.0552 | 0.0979 | OK |
| `rain_mm` | 0.0 | 0.0 | 0.017 | OK |
| `raining` | 0.0 | 0.0 | 0.0162 | OK |
| `humidity` | 0.0465 | 0.0168 | 0.0469 | OK |
| `uv_index` | 0.0038 | 0.0037 | 0.0253 | OK |
| `wind_speed` | 0.1124 | 0.2077 | 0.2038 | DRIFT |
| `wind_deg` | 0.0431 | 0.0225 | 0.0509 | OK |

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
| M12 | 1.16% | 0.2 |

![Operational Checks — Rain Seasonality & 24h AQI Movement](../assets/eda/eda_operational_checks.png)

*Explanation (live snapshot):* Rain rate swings from `1.16%` (M12) to `23.76%` (M08, overall `7.36%`), while median 24-hour AQI movement is `14.0` points.

---

## Dataset Verdict & Model Readiness Recommendations

### Overall Dataset Verdict
- **Data Quality:** **High.** Continuous hourly ERA5/CAMS archive (`37387` rows, `0` gap(s), `149` minor row-wise bound fixes). Ready for production forecasting once `:15` live timestamps are snapped to UTC hours.
- **Drift Verdict:** Seven of eight targets are stable across years; flagged/watch drift column(s): `wind_speed (PSI=0.2077)`. Mitigate with a past-only 30-day rolling anomaly and causal exponential recency weights on `train`.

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
