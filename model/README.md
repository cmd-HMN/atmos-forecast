<div align="center">

# AgentWeather Model Registry & Baseline Benchmark

Extensible model registry, leakage-free CV & training runner, automated champion selection, and persistence benchmark comparison for 24-hour weather and AQI forecasting.

![Python](https://img.shields.io/badge/python-3.12+-3776AB?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.9+-F7931E?logo=scikit-learn&logoColor=white)
![Models](https://img.shields.io/badge/registered-4%20models-11557C)
![Champion](https://img.shields.io/badge/champion-linear__v4__tab__scaled-1b9e77)
![Hopsworks](https://img.shields.io/badge/storage-Hopsworks-00A699)
![License](https://img.shields.io/badge/license-MIT-green)

</div>

---

*Generated dynamically on **2026-12-06 16:12 UTC** from the live model registry run.*

Contents

- [Champion Model & Sanity Gates](#champion-model--sanity-gates)
- [Test-Split RMSE Leaderboard (Persistence vs Registered Models)](#test-split-rmse-leaderboard-persistence-vs-registered-models)
    - [Overall Ranking](#overall-ranking)
    - [Per-Target Test RMSE (Lower is Better; Best in Bold)](#per-target-test-rmse-lower-is-better-best-in-bold)
- [Champion vs 24h Persistence Baseline (`test` split)](#champion-vs-24h-persistence-baseline-test-split)
- [Best Model per Target](#best-model-per-target)
- [Statistical Family Benchmark (`model/statistical/`)](#statistical-family-benchmark-modelstatistical)
- [Explainability (SHAP & LIME)](#explainability-shap--lime)
- [Saved Model Artifacts (`models/`)](#saved-model-artifacts-models)
- [Quick Start (CLI)](#quick-start-cli)
- [Extending the Registry (Future Models)](#extending-the-registry-future-models)
- [Resources](#resources)
- [Data Source and License](#data-source-and-license)
- [Author](#author)

---

## Champion Model & Sanity Gates

| Field | Value |
| --- | --- |
| **Champion (Main Model)** | `linear_v4_tab_scaled` |
| **Family / Dataset** | `baseline` / `tab_scaled` |
| **Saved Artifact** | `models/baseline/linear_v4_tab_scaled.pkl` |
| **KPI Targets Beaten vs Persistence** | `9/9` |
| **Mean Test RMSE Reduction** | **14.05%** |
| **Sanity Gates** | `PASS` (`finite=True`, `bounds=True`, `pickle_reload=True`) |

---

## Test-Split RMSE Leaderboard (Persistence vs Registered Models)

### Overall Ranking

| Model | Family | Dataset | Mean RMSE Gain | KPIs Beaten | Sanity Gates |
| --- | --- | --- | ---: | ---: | --- |
| `persistence_24h` | `reference` | `tab_raw` | 0.00% | 0/9 | PASS |
| `linear_v1_tab_raw` | `baseline` | `tab_raw` | 2.83% | 7/9 | PASS |
| `linear_v2_tab_scaled` | `baseline` | `tab_scaled` | 13.10% | 9/9 | PASS |
| `linear_v3_tab_scaled` | `baseline` | `tab_scaled` | 13.23% | 9/9 | PASS |
| `linear_v4_tab_scaled` | `baseline` | `tab_scaled` | 14.05% | 9/9 | PASS |

### Per-Target Test RMSE (Lower is Better; Best in Bold)

| Target | `persistence_24h` | `linear_v1_tab_raw` | `linear_v2_tab_scaled` | `linear_v3_tab_scaled` | `linear_v4_tab_scaled` | 
| --- | ---: | ---: | ---: | ---: | ---: | 
| `y_aqi` | 28.455 | 25.195 | **22.514** | 23.142 | 23.452 | 
| `y_temp` | 1.972 | 1.916 | 1.860 | 1.857 | **1.804** | 
| `y_humidity` | 9.978 | 9.250 | 8.721 | **8.605** | 8.660 | 
| `y_uv_index` | 0.515 | 0.519 | 0.458 | 0.459 | **0.457** | 
| `y_wind_speed` | 1.079 | 0.953 | 0.947 | 1.007 | **0.943** | 
| `y_wind_u` | 1.549 | 1.343 | 1.295 | **1.283** | **1.283** | 
| `y_wind_v` | 1.309 | 1.103 | 1.069 | **1.027** | **1.027** | 
| `y_raining` | 0.322 | 0.486 | 0.314 | **0.304** | **0.304** | 
| `y_rain_wet_mm` | 2.077 | 1.771 | 1.700 | **1.683** | **1.683** | 

![Test RMSE Leaderboard](../assets/model/baseline_leaderboard_rmse.png)

*Explanation (live snapshot):* Compares 24-hour persistence (`persistence_24h`) against every registered model across all 9 KPI targets on the chronological `test` split.

---

## Champion vs 24h Persistence Baseline (`test` split)

| Target | Baseline RMSE | Champion RMSE | RMSE Change | Baseline MAE | Champion MAE | Baseline R² | Champion R² | Improved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `y_aqi` | 28.4554 | 23.4524 | -17.58% | 19.5127 | 16.344 | 0.6458 | 0.7594 | PASS |
| `y_temp` | 1.9722 | 1.804 | -8.53% | 1.3493 | 1.3138 | 0.938 | 0.9481 | PASS |
| `y_humidity` | 9.9783 | 8.6599 | -13.21% | 7.0456 | 6.3909 | 0.7756 | 0.831 | PASS |
| `y_uv_index` | 0.515 | 0.4567 | -11.32% | 0.1861 | 0.199 | 0.9382 | 0.9514 | PASS |
| `y_wind_speed` | 1.0789 | 0.943 | -12.6% | 0.8017 | 0.7503 | -0.3742 | -0.0497 | PASS |
| `y_wind_u` | 1.5486 | 1.2831 | -17.14% | 1.1655 | 0.9933 | -0.1214 | 0.2302 | PASS |
| `y_wind_v` | 1.3091 | 1.0272 | -21.53% | 0.9477 | 0.7642 | -0.3891 | 0.1448 | PASS |
| `y_raining` | 0.3221 | 0.304 | -5.62% | 0.1038 | 0.0924 | -0.5726 | -0.4004 | PASS |
| `y_rain_wet_mm` | 2.0767 | 1.6834 | -18.94% | 1.0068 | 0.879 | -0.4913 | 0.0201 | PASS |

![Champion vs Persistence](../assets/model/champion_vs_persistence.png)

*Explanation (live snapshot):* Positive bars indicate lower Test RMSE than 24-hour persistence for the winning model (`linear_v4_tab_scaled`).

---

## Best Model per Target

| Target | Winning Model | Model Test RMSE | Persistence RMSE |
| --- | --- | ---: | ---: |
| `y_aqi` | `linear_v2_tab_scaled` | 22.514 | 28.4554 |
| `y_temp` | `linear_v4_tab_scaled` | 1.804 | 1.9722 |
| `y_humidity` | `linear_v3_tab_scaled` | 8.6054 | 9.9783 |
| `y_uv_index` | `linear_v4_tab_scaled` | 0.4567 | 0.515 |
| `y_wind_speed` | `linear_v4_tab_scaled` | 0.943 | 1.0789 |
| `y_wind_u` | `linear_v3_tab_scaled` | 1.2831 | 1.5486 |
| `y_wind_v` | `linear_v3_tab_scaled` | 1.0272 | 1.3091 |
| `y_raining` | `linear_v3_tab_scaled` | 0.304 | 0.3221 |
| `y_rain_wet_mm` | `linear_v3_tab_scaled` | 1.6834 | 2.0767 |

---

## Statistical Family Benchmark (`model/statistical/`)

Registered on the 20-feature `series_*.parquet` variant (issue-time weather/AQI + diurnal/annual Fourier harmonics) via `@ModelRegistry.register` (`fourier_ols_v1_series`, `prophet_v1_series`):

| Model | Mean Test RMSE Gain | KPIs Beaten | `y_aqi` | `y_temp` | `y_humidity` | `y_wind_speed` | `y_rain_wet_mm` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `persistence_24h` | 0.00% | 0/9 | 28.455 | 1.972 | 9.978 | 1.079 | 2.077 |
| **`fourier_ols_v1_series`** | **+12.63%** | **9/9** | 23.203 | 1.850 | 8.906 | 0.983 | 1.668 |
| **`prophet_v1_series`** (`growth="flat"`) | **+12.22%** | **9/9** | **23.106** | 1.857 | **8.841** | 0.995 | 1.668 |
| `SARIMAX(1,0,1)` (`trend="c"`, `8760h`) | +4.38% | 7/9 | 24.124 | 2.635 | 10.808 | 0.990 | 1.668 |

![Statistical Family Benchmark](../assets/model/statistical_leaderboard_rmse.png)

![7-Day Statistical Forecast Traces](../assets/model/statistical_forecast_traces.png)

![Prophet Decomposition — Lahore AQI](../assets/model/prophet_components_aqi.png)

- **Why `series_*.parquet` (20 features) instead of `tab_scaled` (145 features):** Unregularized OLS overfits heavily on 145 correlated lags (adding L2 simply reduces it to Ridge `linear_v2..v4`), while Prophet with 145 extra regressors is slow in CmdStan and prone to overfitting. Keeping statistical models on compact Fourier + exogenous observations preserves a clean family contrast against Classical ML and Deep Learning.
- **Why `linear_v4_tab_scaled` remains the default champion:** `linear_v4_tab_scaled` (`+14.05%` mean gain) leverages 1–48h lags, rolling stats, delta reconstruction, and wind recency weights to edge out `fourier_ols_v1_series` (`+12.63%`, 9/9 KPIs) and `prophet_v1_series` (`+12.22%`, 9/9 KPIs) overall — though Prophet achieves the lowest `y_aqi` RMSE (`23.106` vs `23.452`).
- **Why Prophet/SARIMAX are not retrained on every CI drift run:** `SARIMAX` (`+4.38%`) is kept as a diagnostic benchmark only, and Prophet takes ~2–3 min on CPU via CmdStan, so automated LangGraph drift retraining defaults to fast Ridge baselines (`family="baseline"`).

---

## Explainability (SHAP & LIME)

Model-agnostic explainability (`model/explain/`, [analysis_p1.ipynb](notebooks/analysis_p1.ipynb)) auto-dispatches `LinearExplainer`, `TreeExplainer`, or `KernelExplainer` alongside `LimeTabularExplainer` for any registered `ModelRegistry` model and exports JSON summaries to `models/explain/`.

![Global SHAP Feature Importance](../assets/model/shap_global_importance.png)

![Local SHAP Attribution](../assets/model/shap_local_latest.png)

![SHAP Beeswarm — y_aqi](../assets/model/shap_beeswarm_aqi.png)

![Local LIME Attribution](../assets/model/lime_local_latest.png)

![SHAP vs LIME Agreement](../assets/model/shap_vs_lime_agreement.png)

- **RP-1 (Zero-Leakage Verification):** Top global `mean |SHAP|` drivers across all six metrics are causal past lags, seasonal/diurnal encodings (`month_cos`, `hour_sin`, `hour_cos`), and physical drivers (`pm25`, `cloud_cover`, `pressure_lag_48h`).
- **RP-2 (24h Mean-Reversion):** In the `y_aqi` beeswarm, high current AQI values map to negative 24h deltas while low AQI values map to positive deltas, confirming Lahore smog mean-reversion.
- **RP-3 (Collinearity Caught by SHAP):** Opposite-sign `pm25_lag_48h` / `pm10_lag_48h` bars highlight particulate collinearity under Ridge regularization, motivating tree and sequence model families.
- **RP-4 (LIME Slope vs SHAP Contribution):** LIME reports local slopes (`w_i`), whereas SHAP reports actual contributions (`w_i * (x_i - mean)`), so features below their annual mean naturally flip sign between the two plots.

---

## Saved Model Artifacts (`models/`)

| Artifact Path | Family | Size (KB) | Description |
| --- | --- | ---: | --- |
| `models/baseline/linear_v1_tab_raw.pkl` | `baseline` | 41.1 | OLS + balanced LogReg + wet-only OLS on tab_raw (no bounds clipping). |
| `models/baseline/linear_v2_tab_scaled.pkl` | `baseline` | 25.1 | Ridge(alpha=100) + val-tuned LogReg + wet-only Ridge + bounds clipping on tab_scaled. |
| `models/baseline/linear_v3_tab_scaled.pkl` | `baseline` | 28.6 | Per-target RidgeCV (48h-gap TimeSeriesSplit) + wind recency weights + LogReg(C=0.2) on tab_scaled. |
| `models/baseline/linear_v4_tab_scaled.pkl` | `baseline` | 28.6 | Delta-reconstructed RidgeCV (y_hat = x(t) + yd_hat) + wind recency weights + bounds clipping on tab_scaled. |

---

## Quick Start (CLI)

```bash
uv run atmos model
uv run atmos model --family baseline
uv run atmos model --models linear_v2_tab_scaled linear_v4_tab_scaled
uv run atmos model --eval-only
uv run atmos model --push
uv run atmos model --skip-plots --no-readme --norich
```

Logs (including full tracebacks on error) are written to `log/model.log`.

---

## Extending the Registry (Future Models)

Any new model family (`trees`, `neural`, `series`) integrates automatically by subclassing `BaseModel` and applying `@ModelRegistry.register`:

```python
from model.core.base import BaseModel
from model.registry import ModelRegistry


@ModelRegistry.register
class LightGBMV1(BaseModel):
    family = "trees"
    name = "lgbm"
    version = "v1"
    dataset_variant = "tab_raw"
```

Artifacts automatically save to `models/<family>/<name>_<version>_<dataset_variant>.pkl`, run through `ChampionSelector` validation-only promotion and sanity gates (`should_promote` replaces `champion.json` and pushes to Hopsworks only when a challenger beats the existing champion on validation), and are served via `model.registry.inference` (`load_champion`, `predict_latest` returning 24-hour hourly trajectories).

---

## Resources

- [Scikit-Learn Linear Models & TimeSeriesSplit](https://scikit-learn.org/stable/modules/linear_model.html)
- [Hopsworks Feature Store](https://www.hopsworks.ai/)
- [Open-Meteo API Documentation](https://open-meteo.com/en/docs)
- [Polars Documentation](https://docs.pola.rs/)

## Data Source and License

Data is sourced from [Open-Meteo](https://open-meteo.com/), licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). Code in this repository is licensed under the [MIT License](../LICENSE).

## Author

Hafiz Muhammad Noor · [GitHub](https://github.com/cmd-HMN) · [Website](https://hafiz-muhammad-noor.site)
