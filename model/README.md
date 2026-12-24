<div align="center">

# AgentWeather Model Registry & Baseline Benchmark

Extensible model registry, leakage-free CV & training runner, automated champion selection, and persistence benchmark comparison for 24-hour weather and AQI forecasting.

![Python](https://img.shields.io/badge/python-3.12+-3776AB?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.9+-F7931E?logo=scikit-learn&logoColor=white)
![Models](https://img.shields.io/badge/registered-13%20models-11557C)
![Champion](https://img.shields.io/badge/champion-fourier__ridge__v2__tab__scaled-1b9e77)
![Hopsworks](https://img.shields.io/badge/storage-Hopsworks-00A699)
![License](https://img.shields.io/badge/license-MIT-green)

</div>

---

*Generated dynamically on **2026-12-24 05:25 UTC** from the live model registry run.*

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
| **Champion (Main Model)** | `fourier_ridge_v2_tab_scaled` |
| **Family / Dataset** | `statistical` / `tab_scaled` |
| **Saved Artifact** | `models/statistical/fourier_ridge_v2_tab_scaled.pkl` |
| **KPI Targets Beaten vs Persistence** | `9/9` |
| **Mean Test RMSE Reduction** | **16.04%** |
| **Sanity Gates** | `PASS` (`finite=True`, `bounds=True`, `pickle_reload=True`) |

---

## Test-Split RMSE Leaderboard (Persistence vs Registered Models)

### Overall Ranking

| Model | Family | Dataset | Mean RMSE Gain | KPIs Beaten | Sanity Gates |
| --- | --- | --- | ---: | ---: | --- |
| `persistence_24h` | `reference` | `tab_raw` | 0.00% | 0/9 | PASS |
| `linear_v1_tab_raw` | `baseline` | `tab_raw` | 2.72% | 7/9 | PASS |
| `linear_v2_tab_scaled` | `baseline` | `tab_scaled` | 13.06% | 9/9 | PASS |
| `linear_v3_tab_scaled` | `baseline` | `tab_scaled` | 13.18% | 9/9 | PASS |
| `linear_v4_tab_scaled` | `baseline` | `tab_scaled` | 14.01% | 9/9 | PASS |
| `fourier_ols_v1_series` | `statistical` | `series` | 12.63% | 9/9 | PASS |
| `fourier_ridge_v2_tab_scaled` | `statistical` | `tab_scaled` | 16.04% | 9/9 | PASS |
| `prophet_exog_v2_tab_scaled` | `statistical` | `tab_scaled` | 14.41% | 9/9 | PASS |
| `prophet_v1_series` | `statistical` | `series` | 12.26% | 9/9 | PASS |
| `res_bigru_v1_seq` | `deep` | `seq` | 12.98% | 9/9 | PASS |
| `patchtst_res_v2_seq` | `deep` | `seq` | 12.98% | 9/9 | PASS |
| `itransformer_res_v3_seq` | `deep` | `seq` | 13.85% | 9/9 | PASS |
| `dlinear_grn_v4_seq` | `deep` | `seq` | 13.75% | 9/9 | PASS |
| `deep_ensemble_v5_seq` | `deep` | `seq` | 16.02% | 9/9 | PASS |

### Per-Target Test RMSE (Lower is Better; Best in Bold)

| Target | `persistence_24h` | `linear_v1_tab_raw` | `linear_v2_tab_scaled` | `linear_v3_tab_scaled` | `linear_v4_tab_scaled` | `fourier_ols_v1_series` | `fourier_ridge_v2_tab_scaled` | `prophet_exog_v2_tab_scaled` | `prophet_v1_series` | `res_bigru_v1_seq` | `patchtst_res_v2_seq` | `itransformer_res_v3_seq` | `dlinear_grn_v4_seq` | `deep_ensemble_v5_seq` | 
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | 
| `y_aqi` | 28.362 | 25.158 | **22.424** | 23.019 | 23.321 | 23.128 | 23.256 | 22.942 | 23.019 | 24.774 | 23.991 | 24.252 | 24.404 | 23.401 | 
| `y_temp` | 1.961 | 1.906 | 1.851 | 1.847 | 1.795 | 1.840 | **1.789** | 1.851 | 1.846 | 1.941 | 1.929 | 1.883 | 1.867 | 1.823 | 
| `y_humidity` | 9.992 | 9.245 | 8.723 | **8.611** | 8.665 | 8.902 | 8.709 | 9.158 | 8.832 | 9.441 | 9.183 | 8.962 | 8.939 | 8.805 | 
| `y_uv_index` | 0.513 | 0.519 | 0.458 | 0.459 | 0.457 | 0.481 | 0.453 | 0.453 | 0.475 | 0.475 | 0.478 | 0.484 | 0.460 | **0.448** | 
| `y_wind_speed` | 1.071 | 0.945 | 0.940 | 1.000 | 0.936 | 0.975 | 0.948 | 1.011 | 0.986 | **0.886** | 0.917 | 0.909 | 0.962 | 0.891 | 
| `y_wind_u` | 1.547 | 1.337 | 1.290 | 1.278 | 1.278 | **1.264** | 1.290 | 1.302 | 1.310 | 1.306 | 1.339 | 1.288 | 1.282 | 1.273 | 
| `y_wind_v` | 1.297 | 1.095 | 1.061 | 1.019 | 1.019 | 1.046 | **1.019** | 1.038 | 1.062 | 1.077 | 1.057 | 1.075 | 1.100 | 1.052 | 
| `y_raining` | 0.318 | 0.482 | 0.311 | 0.301 | 0.301 | 0.300 | 0.240 | 0.240 | 0.300 | 0.242 | 0.244 | **0.237** | 0.240 | 0.239 | 
| `y_rain_wet_mm` | 2.074 | 1.769 | 1.698 | 1.682 | 1.682 | **1.666** | 1.679 | 1.679 | **1.666** | 1.733 | 1.753 | 1.746 | 1.718 | 1.726 | 

![Test RMSE Leaderboard](../assets/model/baseline_leaderboard_rmse.png)

*Explanation (live snapshot):* Compares 24-hour persistence (`persistence_24h`) against every registered model across all 9 KPI targets on the chronological `test` split.

---

## Champion vs 24h Persistence Baseline (`test` split)

| Target | Baseline RMSE | Champion RMSE | RMSE Change | Baseline MAE | Champion MAE | Baseline R² | Champion R² | Improved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `y_aqi` | 28.3619 | 23.2557 | -18.0% | 19.5415 | 16.2311 | 0.6389 | 0.7572 | PASS |
| `y_temp` | 1.9607 | 1.7889 | -8.76% | 1.3441 | 1.3023 | 0.9406 | 0.9505 | PASS |
| `y_humidity` | 9.9916 | 8.7086 | -12.84% | 7.062 | 6.3835 | 0.7726 | 0.8272 | PASS |
| `y_uv_index` | 0.5133 | 0.4532 | -11.71% | 0.1853 | 0.2061 | 0.9374 | 0.9512 | PASS |
| `y_wind_speed` | 1.071 | 0.9479 | -11.49% | 0.7969 | 0.7559 | -0.3799 | -0.081 | PASS |
| `y_wind_u` | 1.5474 | 1.2895 | -16.67% | 1.167 | 1.0033 | -0.1324 | 0.2136 | PASS |
| `y_wind_v` | 1.2973 | 1.0188 | -21.47% | 0.9396 | 0.7622 | -0.3809 | 0.1484 | PASS |
| `y_raining` | 0.3177 | 0.2402 | -24.39% | 0.1009 | 0.0942 | -0.5733 | 0.1004 | PASS |
| `y_rain_wet_mm` | 2.0741 | 1.6789 | -19.05% | 1.0047 | 0.877 | -0.4906 | 0.0234 | PASS |

![Champion vs Persistence](../assets/model/champion_vs_persistence.png)

*Explanation (live snapshot):* Positive bars indicate lower Test RMSE than 24-hour persistence for the winning model (`fourier_ridge_v2_tab_scaled`).

---

## Best Model per Target

| Target | Winning Model | Model Test RMSE | Persistence RMSE |
| --- | --- | ---: | ---: |
| `y_aqi` | `linear_v2_tab_scaled` | 22.4242 | 28.3619 |
| `y_temp` | `fourier_ridge_v2_tab_scaled` | 1.7889 | 1.9607 |
| `y_humidity` | `linear_v3_tab_scaled` | 8.6114 | 9.9916 |
| `y_uv_index` | `deep_ensemble_v5_seq` | 0.4482 | 0.5133 |
| `y_wind_speed` | `res_bigru_v1_seq` | 0.8856 | 1.071 |
| `y_wind_u` | `fourier_ols_v1_series` | 1.2644 | 1.5474 |
| `y_wind_v` | `fourier_ridge_v2_tab_scaled` | 1.0188 | 1.2973 |
| `y_raining` | `itransformer_res_v3_seq` | 0.2375 | 0.3177 |
| `y_rain_wet_mm` | `fourier_ols_v1_series` | 1.6661 | 2.0741 |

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

## Deep Learning Family Benchmark (`model/deep/`)

Registered via `@ModelRegistry.register` on 72-hour sliding sequence windows (`seq_{train,val,test}.npz`, `(N, 72, 154)`, [deep_p1.ipynb](notebooks/deep_p1.ipynb)) with exact 24h persistence skip connections (`p_scaled + delta`), highway linear skips from `X[:, -1, :]`, and RMSE-gain-aligned multi-task loss:

| Model | Mean Test RMSE Gain | KPIs Beaten | `y_aqi` | `y_temp` | `y_humidity` | `y_uv_index` | `y_wind_speed` | `y_raining` | `y_rain_wet_mm` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `persistence_24h` | 0.00% | 0/9 | 28.362 | 1.961 | 9.992 | 0.513 | 1.071 | 0.318 | 2.074 |
| **`deep_ensemble_v5_seq`** *(Deep Champion)* | **+16.02%** | **9/9** | **23.401** | **1.823** | **8.805** | **0.448** | 0.891 | 0.239 | 1.726 |
| `itransformer_res_v3_seq` | +13.85% | 9/9 | 24.252 | 1.883 | 8.962 | 0.484 | 0.909 | **0.237** | 1.746 |
| `dlinear_grn_v4_seq` | +13.75% | 9/9 | 24.404 | 1.867 | 8.939 | 0.460 | 0.962 | 0.240 | **1.718** |
| `res_bigru_v1_seq` | +12.98% | 9/9 | 24.774 | 1.941 | 9.441 | 0.475 | **0.886** | 0.242 | 1.733 |
| `patchtst_res_v2_seq` | +12.98% | 9/9 | 23.991 | 1.929 | 9.183 | 0.478 | 0.917 | 0.244 | 1.753 |

![Deep Learning Family Benchmark](../assets/model/deep_leaderboard_rmse.png)

![7-Day Deep Learning Forecast Traces](../assets/model/deep_forecast_traces.png)

- **All-time records on wind, UV, and rain:** `deep_ensemble_v5_seq` (`+16.02%` Test, `+15.77%` Val, 9/9 KPIs) matches `fourier_ridge_v2_tab_scaled` (`+16.02%`) overall while setting the lowest Test RMSE across all 3 families on `y_wind_speed` (`0.886` BiGRU / `0.891` ensemble), `y_uv_index` (`0.448`), and `y_raining` (`0.237` iTransformer / `0.239` ensemble).
- **CPU-safe lazy PyTorch:** Weights are stored as device-agnostic CPU NumPy arrays inside standard `.pkl` bundles and `torch` is lazily imported (`uv sync --extra deep`), keeping CPU-only CI and HuggingFace Spaces lightweight.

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
| `models/baseline/linear_v2_tab_scaled.pkl` | `baseline` | 25.2 | Ridge(alpha=100) + val-tuned LogReg + wet-only Ridge + bounds clipping on tab_scaled. |
| `models/baseline/linear_v3_tab_scaled.pkl` | `baseline` | 28.6 | Per-target RidgeCV (48h-gap TimeSeriesSplit) + wind recency weights + LogReg(C=0.2) on tab_scaled. |
| `models/baseline/linear_v4_tab_scaled.pkl` | `baseline` | 28.6 | Delta-reconstructed RidgeCV (y_hat = x(t) + yd_hat) + wind recency weights + bounds clipping on tab_scaled. |
| `models/statistical/fourier_ols_v1_series.pkl` | `statistical` | 25641.1 | Statsmodels OLS + Logit with exogenous weather/AQI and diurnal/annual Fourier harmonics on series. |
| `models/statistical/fourier_ridge_v2_tab_scaled.pkl` | `statistical` | 18.6 |  |
| `models/statistical/prophet_exog_v2_tab_scaled.pkl` | `statistical` | 28681.5 |  |
| `models/statistical/prophet_v1_series.pkl` | `statistical` | 24563.7 | Meta Prophet (growth=flat, daily+yearly seasonality) with exogenous weather/AQI regressors + Logit rain model on series. |
| `models/deep/res_bigru_v1_seq.pkl` | `deep` | 1178.6 | 2-layer Bidirectional GRU + temporal attention + highway linear skip + exact 24h persistence skip on 72h seq_*.npz windows. |
| `models/deep/patchtst_res_v2_seq.pkl` | `deep` | 1535.8 | Cross-channel PatchTST (6h overlapping patches, 2-layer Pre-LN Transformer) + highway linear skip + exact 24h persistence skip on 72h seq_*.npz. |
| `models/deep/itransformer_res_v3_seq.pkl` | `deep` | 386.7 | Inverted Transformer (cross-variable self-attention across 154 weather/AQI tokens) + highway linear skip + exact 24h persistence skip on 72h seq_*.npz. |
| `models/deep/dlinear_grn_v4_seq.pkl` | `deep` | 1353.1 | DLinear moving-average trend/seasonal decomposition + Gated Residual Network + highway linear skip + exact 24h persistence skip on 72h seq_*.npz. |
| `models/deep/deep_ensemble_v5_seq.pkl` | `deep` | 4440.4 | Validation-fitted convex ensemble of ResidualBiGRU, ResidualPatchTST, ResidualITransformer, and ResidualDLinearGRN on 72h seq_*.npz windows. |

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
