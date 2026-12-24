<div align="center">

# AgentWeather Model Registry & Baseline Benchmark

Extensible model registry, leakage-free CV & training runner, automated champion selection, and persistence benchmark comparison for 24-hour weather and AQI forecasting.

![Python](https://img.shields.io/badge/python-3.12+-3776AB?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.9+-F7931E?logo=scikit-learn&logoColor=white)
![Models](https://img.shields.io/badge/registered-8%20models-11557C)
![Champion](https://img.shields.io/badge/champion-fourier__ridge__v2__tab__scaled-1b9e77)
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

Registered via `@ModelRegistry.register` across both the 20-feature `series_*.parquet` variant (`fourier_ols_v1_series`, `prophet_v1_series`) and the 154-feature `tab_scaled` variant (`fourier_ridge_v2_tab_scaled`, `prophet_exog_v2_tab_scaled`):

| Model | Mean Test RMSE Gain | KPIs Beaten | `y_aqi` | `y_temp` | `y_humidity` | `y_wind_speed` | `y_raining` | `y_rain_wet_mm` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `persistence_24h` | 0.00% | 0/9 | 28.455 | 1.972 | 9.978 | 1.079 | 0.322 | 2.077 |
| **`fourier_ridge_v2_tab_scaled`** *(Global Champion)* | **+16.02%** | **9/9** | 23.383 | **1.796** | **8.701** | **0.957** | **0.244** | 1.681 |
| **`prophet_exog_v2_tab_scaled`** | **+14.39%** | **9/9** | **23.026** | 1.862 | 9.168 | 1.020 | **0.244** | 1.681 |
| `fourier_ols_v1_series` | +12.63% | 9/9 | 23.203 | 1.850 | 8.906 | 0.983 | 0.305 | **1.667** |
| `prophet_v1_series` (`growth="flat"`) | +12.22% | 9/9 | 23.106 | 1.857 | 8.841 | 0.995 | 0.305 | **1.667** |
| `SARIMAX(1,0,1)` *(diagnostic only)* | +4.38% | 7/9 | 24.124 | 2.635 | 10.808 | 0.990 | 0.305 | 1.668 |

![Statistical Family Benchmark](../assets/model/statistical_leaderboard_rmse.png)

![7-Day Statistical Forecast Traces](../assets/model/statistical_forecast_traces.png)

![Prophet Decomposition — Lahore AQI](../assets/model/prophet_components_aqi.png)

- **Why `fourier_ridge_v2_tab_scaled` is the active global champion (`family="auto"`):** Combining 154 `tab_scaled` features + 8 Fourier harmonics with 24h delta `RidgeCV` and removing `class_weight="balanced"` from rain `LogisticRegression` lifted `y_raining` RMSE from `0.304` to `0.244` (`+24.3%`) and overall Test gain to **`+16.02%`** (`+16.15%` Val, 9/9 KPIs), beating `linear_v4_tab_scaled` (`+14.05%`) by `+1.97 pp`.
- **Prophet v2 (`prophet_exog_v2_tab_scaled`):** Adding causal exogenous regressors to flat-growth Prophet achieved **`+14.39%`** Test gain (9/9 KPIs) and the best statistical `y_aqi` RMSE (`23.026`).
- **Automated drift retraining:** `tools/drift/tools.py` retrains `family="all"` (`baseline` + `statistical`) when model drift crosses threshold on daily runs and promotes only if validation RMSE beats the existing champion. `SARIMAX` (`+4.38%`) remains an unregistered diagnostic benchmark.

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
| `models/statistical/fourier_ridge_v2_tab_scaled.pkl` | `statistical` | 18.6 | Global champion: Delta RidgeCV on 154 tab_scaled features + 8 Fourier harmonics + calibrated LogReg. |
| `models/statistical/prophet_exog_v2_tab_scaled.pkl` | `statistical` | 28681.5 | Flat-growth Prophet + top causal exogenous regressors from tab_scaled (`y_aqi` 23.026 RMSE). |
| `models/statistical/fourier_ols_v1_series.pkl` | `statistical` | 25641.1 | Unregularized Fourier OLS on 20-feature `series_*.parquet`. |
| `models/statistical/prophet_v1_series.pkl` | `statistical` | 24563.7 | Flat-growth Prophet on 20-feature `series_*.parquet`. |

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
