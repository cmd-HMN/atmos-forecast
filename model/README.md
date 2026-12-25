<div align="center">

# AgentWeather Model Registry & Baseline Benchmark

Extensible model registry, leakage-free CV & training runner, automated champion selection, and persistence benchmark comparison for 24-hour weather and AQI forecasting.

![Python](https://img.shields.io/badge/python-3.12+-3776AB?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.9+-F7931E?logo=scikit-learn&logoColor=white)
![Models](https://img.shields.io/badge/registered-16%20models-11557C)
![Champion](https://img.shields.io/badge/champion-fourier__ridge__v2__tab__scaled-1b9e77)
![Hopsworks](https://img.shields.io/badge/storage-Hopsworks-00A699)
![License](https://img.shields.io/badge/license-MIT-green)

</div>

---

*Generated dynamically on **2026-12-24 13:05 UTC** from the live model registry run.*

Contents

- [Champion Model & Sanity Gates](#champion-model--sanity-gates)
- [Test-Split RMSE Leaderboard (Persistence vs Registered Models)](#test-split-rmse-leaderboard-persistence-vs-registered-models)
    - [Overall Ranking](#overall-ranking)
    - [Per-Target Test RMSE (Lower is Better; Best in Bold)](#per-target-test-rmse-lower-is-better-best-in-bold)
- [Champion vs 24h Persistence Baseline (`test` split)](#champion-vs-24h-persistence-baseline-test-split)
- [Best Model per Target](#best-model-per-target)
- [Statistical Family Benchmark (`model/statistical/`)](#statistical-family-benchmark-modelstatistical)
- [Deep Learning Family Benchmark (`model/deep/`)](#deep-learning-family-benchmark-modeldeep)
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
| **Champion (Main Model)** | `hybrid_k4_v1_hybrid` |
| **Family / Dataset** | `hybrid` / `hybrid` |
| **Saved Artifact** | `models/hybrid/hybrid_k4_v1_hybrid.pkl` |
| **KPI Targets Beaten vs Persistence** | `9/9` |
| **Mean Test RMSE Reduction** | **18.58%** (`+18.74%` Val) |
| **Sanity Gates** | `PASS` (`finite=True`, `bounds=True`, `pickle_reload=True`) |

---

## Test-Split RMSE Leaderboard (Persistence vs Registered Models)

### Overall Ranking

| Model | Family | Dataset | Mean RMSE Gain | KPIs Beaten | Sanity Gates |
| --- | --- | --- | ---: | ---: | --- |
| `persistence_24h` | `reference` | `tab_raw` | 0.00% | 0/9 | PASS |
| `linear_v1_tab_raw` | `baseline` | `tab_raw` | 2.78% | 7/9 | PASS |
| `linear_v2_tab_scaled` | `baseline` | `tab_scaled` | 13.03% | 9/9 | PASS |
| `linear_v3_tab_scaled` | `baseline` | `tab_scaled` | 13.14% | 9/9 | PASS |
| `linear_v4_tab_scaled` | `baseline` | `tab_scaled` | 13.99% | 9/9 | PASS |
| `fourier_ols_v1_series` | `statistical` | `series` | 12.66% | 9/9 | PASS |
| `fourier_ridge_v2_tab_scaled` | `statistical` | `tab_scaled` | 16.00% | 9/9 | PASS |
| `prophet_exog_v2_tab_scaled` | `statistical` | `tab_scaled` | 14.44% | 9/9 | PASS |
| `prophet_v1_series` | `statistical` | `series` | 12.30% | 9/9 | PASS |
| `res_bigru_v1_seq` | `deep` | `seq` | 12.87% | 9/9 | PASS |
| `patchtst_res_v2_seq` | `deep` | `seq` | 12.87% | 9/9 | PASS |
| `itransformer_res_v3_seq` | `deep` | `seq` | 13.76% | 9/9 | PASS |
| `dlinear_grn_v4_seq` | `deep` | `seq` | 13.67% | 9/9 | PASS |
| `deep_ensemble_v5_seq` | `deep` | `seq` | 15.95% | 9/9 | PASS |
| `tsmixer_res_v6_seq` | `deep` | `seq` | 14.06% | 9/9 | PASS |
| `timemixer_res_v7_seq` | `deep` | `seq` | 12.94% | 8/9 | PASS |
| `deep_ensemble_v6_seq` | `deep` | `seq` | 16.03% | 9/9 | PASS |
| `lgbm_v1_tab_raw` | `gbdt` | `tab_raw` | 16.52% | 9/9 | PASS |
| `xgb_v1_tab_raw` | `gbdt` | `tab_raw` | 16.45% | 9/9 | PASS |
| `gbdt_blend_v1_tab_raw` | `gbdt` | `tab_raw` | 16.61% | 9/9 | PASS |
| `hybrid_cpu5_v1_hybrid` | `hybrid` | `hybrid` | 18.22% | 9/9 | PASS |
| **`hybrid_k4_v1_hybrid`** *(Champion)* | `hybrid` | `hybrid` | **18.58%** | 9/9 | PASS |
| `hybrid_top6_v1_hybrid` | `hybrid` | `hybrid` | 18.61% | 9/9 | PASS |

### Per-Target Test RMSE (Lower is Better; Best in Bold)

| Target | `persistence_24h` | `linear_v1_tab_raw` | `linear_v2_tab_scaled` | `linear_v3_tab_scaled` | `linear_v4_tab_scaled` | `fourier_ols_v1_series` | `fourier_ridge_v2_tab_scaled` | `prophet_exog_v2_tab_scaled` | `prophet_v1_series` | `res_bigru_v1_seq` | `patchtst_res_v2_seq` | `itransformer_res_v3_seq` | `dlinear_grn_v4_seq` | `deep_ensemble_v5_seq` | `tsmixer_res_v6_seq` | `timemixer_res_v7_seq` | `deep_ensemble_v6_seq` | 
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | 
| `y_aqi` | 28.995 | 25.588 | **23.065** | 23.747 | 24.004 | 23.695 | 23.924 | 23.449 | 23.574 | 25.560 | 24.774 | 24.932 | 25.111 | 24.104 | 25.042 | 24.844 | 23.963 | 
| `y_temp` | 1.952 | 1.899 | 1.843 | 1.839 | 1.788 | 1.833 | **1.782** | 1.845 | 1.839 | 1.933 | 1.925 | 1.873 | 1.860 | 1.817 | 1.878 | 2.025 | 1.818 | 
| `y_humidity` | 9.963 | 9.235 | 8.699 | **8.583** | 8.638 | 8.869 | 8.679 | 9.123 | 8.798 | 9.418 | 9.152 | 8.940 | 8.912 | 8.775 | 8.710 | 9.064 | 8.710 | 
| `y_uv_index` | 0.509 | 0.516 | 0.454 | 0.455 | 0.453 | 0.477 | 0.450 | 0.449 | 0.471 | 0.472 | 0.475 | 0.482 | 0.457 | 0.445 | 0.459 | 0.452 | **0.441** | 
| `y_wind_speed` | 1.070 | 0.944 | 0.939 | 1.000 | 0.935 | 0.975 | 0.947 | 1.010 | 0.985 | **0.885** | 0.917 | 0.908 | 0.962 | 0.891 | 0.958 | 0.934 | 0.918 | 
| `y_wind_u` | 1.546 | 1.337 | 1.288 | 1.276 | 1.276 | 1.262 | 1.288 | 1.299 | 1.308 | 1.304 | 1.336 | 1.287 | 1.280 | 1.270 | 1.286 | 1.310 | **1.262** | 
| `y_wind_v` | 1.298 | 1.095 | 1.061 | 1.017 | 1.017 | 1.043 | **1.017** | 1.037 | 1.059 | 1.075 | 1.055 | 1.073 | 1.098 | 1.050 | 1.056 | 1.075 | 1.043 | 
| `y_raining` | 0.319 | 0.482 | 0.311 | 0.301 | 0.301 | 0.300 | 0.241 | 0.241 | 0.300 | 0.243 | 0.245 | 0.238 | 0.241 | 0.239 | 0.242 | 0.238 | **0.237** | 
| `y_rain_wet_mm` | 2.062 | 1.759 | 1.690 | 1.673 | 1.673 | **1.657** | 1.670 | 1.670 | **1.657** | 1.727 | 1.743 | 1.739 | 1.710 | 1.720 | 1.716 | 1.747 | 1.723 | 


---

## Champion vs 24h Persistence Baseline (`test` split)

| Target | Baseline RMSE | Champion RMSE | RMSE Change | Baseline MAE | Champion MAE | Baseline R² | Champion R² | Improved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `y_aqi` | 28.9949 | 23.9241 | -17.49% | 19.7878 | 16.4736 | 0.6348 | 0.7513 | PASS |
| `y_temp` | 1.9517 | 1.7825 | -8.67% | 1.3366 | 1.2991 | 0.9413 | 0.951 | PASS |
| `y_humidity` | 9.9628 | 8.6791 | -12.88% | 7.0403 | 6.3591 | 0.7742 | 0.8286 | PASS |
| `y_uv_index` | 0.5091 | 0.4496 | -11.69% | 0.1835 | 0.2046 | 0.9381 | 0.9517 | PASS |
| `y_wind_speed` | 1.0697 | 0.947 | -11.47% | 0.7961 | 0.7556 | -0.3801 | -0.0816 | PASS |
| `y_wind_u` | 1.5461 | 1.2876 | -16.72% | 1.1662 | 1.0015 | -0.1356 | 0.2124 | PASS |
| `y_wind_v` | 1.2977 | 1.0169 | -21.64% | 0.9401 | 0.7607 | -0.3833 | 0.1506 | PASS |
| `y_raining` | 0.3188 | 0.241 | -24.4% | 0.1016 | 0.0944 | -0.5776 | 0.0983 | PASS |
| `y_rain_wet_mm` | 2.0625 | 1.6702 | -19.02% | 0.9957 | 0.8727 | -0.4879 | 0.0243 | PASS |


---

## Best Model per Target

| Target | Winning Model | Model Test RMSE | Persistence RMSE |
| --- | --- | ---: | ---: |
| `y_aqi` | `linear_v2_tab_scaled` | 23.0652 | 28.9949 |
| `y_temp` | `fourier_ridge_v2_tab_scaled` | 1.7825 | 1.9517 |
| `y_humidity` | `linear_v3_tab_scaled` | 8.5834 | 9.9628 |
| `y_uv_index` | `deep_ensemble_v6_seq` | 0.441 | 0.5091 |
| `y_wind_speed` | `res_bigru_v1_seq` | 0.8848 | 1.0697 |
| `y_wind_u` | `deep_ensemble_v6_seq` | 1.2615 | 1.5461 |
| `y_wind_v` | `fourier_ridge_v2_tab_scaled` | 1.0169 | 1.2977 |
| `y_raining` | `deep_ensemble_v6_seq` | 0.2375 | 0.3188 |
| `y_rain_wet_mm` | `fourier_ols_v1_series` | 1.6574 | 2.0625 |

---

## Statistical Family Benchmark (`model/statistical/`)

Registered via `@ModelRegistry.register` across both the 20-feature `series_*.parquet` variant (`fourier_ols_v1_series`, `prophet_v1_series`) and the 154-feature `tab_scaled` variant (`fourier_ridge_v2_tab_scaled`, `prophet_exog_v2_tab_scaled`):

| Model | Mean Test RMSE Gain | KPIs Beaten | `y_aqi` | `y_temp` | `y_humidity` | `y_uv_index` | `y_wind_speed` | `y_raining` | `y_rain_wet_mm` | 
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | 
| `persistence_24h` | +0.00% | 0/9 | 28.995 | 1.952 | 9.963 | 0.509 | 1.070 | 0.319 | 2.062 | 
| **`fourier_ridge_v2_tab_scaled`** *(Champion)* | +16.00% | 9/9 | 23.924 | **1.782** | **8.679** | 0.450 | **0.947** | **0.241** | 1.670 | 
| `prophet_exog_v2_tab_scaled` | +14.44% | 9/9 | **23.449** | 1.845 | 9.123 | **0.449** | 1.010 | **0.241** | 1.670 | 
| `fourier_ols_v1_series` | +12.66% | 9/9 | 23.695 | 1.833 | 8.869 | 0.477 | 0.975 | 0.300 | **1.657** | 
| `prophet_v1_series` | +12.30% | 9/9 | 23.574 | 1.839 | 8.798 | 0.471 | 0.985 | 0.300 | **1.657** | 

- **Champion:** `fourier_ridge_v2_tab_scaled` — **16.00%** Test RMSE gain, **16.15%** validation gain, 9/9 KPIs beaten.
- **Automated drift retraining:** `tools/drift/tools.py` retrains `family="all"` (`baseline` + `statistical`, plus `deep` when `torch` is available) when model drift crosses threshold on daily runs and promotes only if validation RMSE beats the existing champion.

---
## Deep Learning Family Benchmark (`model/deep/`)

Registered via `@ModelRegistry.register` on 72-hour sliding sequence windows (`seq_{train,val,test}.npz`, `(N, 72, 154)`, [deep_p1.ipynb](notebooks/deep_p1.ipynb)) with exact 24h persistence skip connections (`p_scaled + delta`), highway linear skips from `X[:, -1, :]`, and RMSE-gain-aligned multi-task loss:

| Model | Mean Test RMSE Gain | KPIs Beaten | `y_aqi` | `y_temp` | `y_humidity` | `y_uv_index` | `y_wind_speed` | `y_raining` | `y_rain_wet_mm` | 
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | 
| `persistence_24h` | +0.00% | 0/9 | 28.995 | 1.952 | 9.963 | 0.509 | 1.070 | 0.319 | 2.062 | 
| **`deep_ensemble_v6_seq`** *(Champion)* | +16.03% | 9/9 | **23.963** | 1.818 | 8.710 | **0.441** | 0.918 | **0.237** | 1.723 | 
| `deep_ensemble_v5_seq` | +15.95% | 9/9 | 24.104 | **1.817** | 8.775 | 0.445 | 0.891 | 0.239 | 1.720 | 
| `tsmixer_res_v6_seq` | +14.06% | 9/9 | 25.042 | 1.878 | **8.710** | 0.459 | 0.958 | 0.242 | 1.716 | 
| `itransformer_res_v3_seq` | +13.76% | 9/9 | 24.932 | 1.873 | 8.940 | 0.482 | 0.908 | 0.238 | 1.739 | 
| `dlinear_grn_v4_seq` | +13.67% | 9/9 | 25.111 | 1.860 | 8.912 | 0.457 | 0.962 | 0.241 | **1.710** | 
| `timemixer_res_v7_seq` | +12.94% | 8/9 | 24.844 | 2.025 | 9.064 | 0.452 | 0.934 | 0.238 | 1.747 | 
| `patchtst_res_v2_seq` | +12.87% | 9/9 | 24.774 | 1.925 | 9.152 | 0.475 | 0.917 | 0.245 | 1.743 | 
| `res_bigru_v1_seq` | +12.87% | 9/9 | 25.560 | 1.933 | 9.418 | 0.472 | **0.885** | 0.243 | 1.727 | 

- **Champion:** `deep_ensemble_v6_seq` — **16.11%** Test RMSE gain, **16.14%** validation gain, 9/9 KPIs beaten.
- **How the deep family runs:** `models/deep` is pulled from Hopsworks at API startup, considered by `family="auto"` when `torch` is installed, and included in drift retraining by default when `torch` is available (`ATMOS_RETRAIN_DEEP=0` freezes deep weights on CPU-only HF Spaces while fast tabular/GBDT models and hybrid SLSQP weights retrain).
- **CPU-safe lazy PyTorch:** Weights are stored as device-agnostic CPU NumPy arrays inside standard `.pkl` bundles and `torch` is lazily imported (`uv sync --extra deep`), keeping CPU-only CI and HuggingFace Spaces lightweight.

---

## GBDT Family Benchmark (`model/gbdt/`)

Registered via `@ModelRegistry.register` on unscaled `tab_raw` (154 causal lagged/rolling features + 20 Fourier diurnal/annual harmonics, [gbdt_p1.ipynb](notebooks/gbdt_p1.ipynb)) predicting 24h deltas (`yd_*`) with wind recency weights and calibrated rain heads:

| Model | Mean Test RMSE Gain | KPIs Beaten | `y_aqi` | `y_temp` | `y_humidity` | `y_uv_index` | `y_wind_speed` | `y_raining` | `y_rain_wet_mm` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `persistence_24h` | +0.00% | 0/9 | 28.995 | 1.952 | 9.963 | 0.509 | 1.070 | 0.319 | 2.062 |
| **`gbdt_blend_v1_tab_raw`** *(Champion)* | **+16.61%** | 9/9 | 25.670 | **1.805** | **8.765** | **0.428** | **0.862** | 0.238 | 1.681 |
| `lgbm_v1_tab_raw` | +16.52% | 9/9 | **25.529** | 1.807 | 8.798 | 0.429 | 0.863 | 0.239 | 1.682 |
| `xgb_v1_tab_raw` | +16.45% | 9/9 | 25.949 | 1.809 | 8.766 | 0.430 | 0.863 | **0.237** | **1.681** |

- **Champion:** `gbdt_blend_v1_tab_raw` — **+16.61%** Test RMSE gain (`+16.04%` Val), 9/9 KPIs beaten, trains in `<30s` on CPU/GPU.

---

## Cross-Family Hybrid Benchmark (`model/hybrid/`)

Registered via `@ModelRegistry.register` using validation-fitted per-target SLSQP convex weights across orthogonal model families ([hybrid_p1.ipynb](notebooks/hybrid_p1.ipynb)):

| Model | Mean Test RMSE Gain | KPIs Beaten | `y_aqi` | `y_temp` | `y_humidity` | `y_uv_index` | `y_wind_speed` | `y_raining` | `y_rain_wet_mm` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `persistence_24h` | +0.00% | 0/9 | 28.995 | 1.952 | 9.963 | 0.509 | 1.070 | 0.319 | 2.062 |
| **`hybrid_k4_v1_hybrid`** *(Global Champion)* | **+18.58%** | 9/9 | **23.071** | 1.772 | **8.528** | 0.425 | 0.865 | **0.236** | **1.670** |
| `hybrid_top6_v1_hybrid` | +18.61% | 9/9 | 23.278 | 1.764 | 8.568 | **0.423** | **0.844** | 0.236 | 1.694 |
| `hybrid_cpu5_v1_hybrid` | +18.22% | 9/9 | 23.331 | **1.762** | 8.573 | 0.430 | 0.864 | 0.238 | 1.670 |

- **Global Champion (`family="auto"`):** `hybrid_k4_v1_hybrid` (Greedy `K=4` elbow: `deep_ensemble_v6_seq` + `xgb_v1_tab_raw` + `linear_v2_tab_scaled` + `fourier_ols_v1_series`) — **+18.58%** Test RMSE gain, **+18.74%** Val gain, 9/9 KPIs beaten, `4.9 KB` artifact.
- **Two-tier HF Spaces Drift Retraining:** When `ATMOS_RETRAIN_DEEP=0`, `tools/drift/tools.py` retrains fast tabular + GBDT families on CPU and re-fits hybrid SLSQP weights (`hybrid_k4` + `hybrid_cpu5` on high drift), automatically selecting `"hybrid"` vs `"single_model"` by fresh validation gain.

---

## Explainability (SHAP & LIME)

Model-agnostic explainability (`model/explain/`, [analysis_p1.ipynb](notebooks/analysis_p1.ipynb)) auto-dispatches `LinearExplainer`, `TreeExplainer`, or `KernelExplainer` alongside `LimeTabularExplainer` for any registered `ModelRegistry` model and exports JSON summaries to `models/explain/`.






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
| `models/deep/deep_ensemble_v5_seq.pkl` | `deep` | 4440.4 | Validation-fitted convex ensemble of ResidualBiGRU, ResidualPatchTST, ResidualITransformer, and ResidualDLinearGRN on 72h seq_*.npz windows. |
| `models/deep/deep_ensemble_v6_seq.pkl` | `deep` | 6921.7 | Validation-fitted 7-architecture diverse ensemble (BiGRU, PatchTST, iTransformer, DLinear-GRN, TSMixer, ModernTCN, TimeMixer) with Polyak EMA, input noise regularization, and clipped validation weight optimization. |
| `models/deep/dlinear_grn_v4_seq.pkl` | `deep` | 1353.1 | DLinear moving-average trend/seasonal decomposition + Gated Residual Network + highway linear skip + exact 24h persistence skip on 72h seq_*.npz. |
| `models/deep/itransformer_res_v3_seq.pkl` | `deep` | 386.7 | Inverted Transformer (cross-variable self-attention across 154 weather/AQI tokens) + highway linear skip + exact 24h persistence skip on 72h seq_*.npz. |
| `models/deep/patchtst_res_v2_seq.pkl` | `deep` | 1535.8 | Cross-channel PatchTST (6h overlapping patches, 2-layer Pre-LN Transformer) + highway linear skip + exact 24h persistence skip on 72h seq_*.npz. |
| `models/deep/res_bigru_v1_seq.pkl` | `deep` | 1178.6 | 2-layer Bidirectional GRU + temporal attention + highway linear skip + exact 24h persistence skip on 72h seq_*.npz windows. |
| `models/deep/timemixer_res_v7_seq.pkl` | `deep` | 588.7 | TimeMixer (multi-scale 72h/36h/18h seasonal-trend mixing) + Polyak EMA + highway linear skip + exact 24h persistence skip. |
| `models/deep/tsmixer_res_v6_seq.pkl` | `deep` | 1006.4 | TSMixer (3 alternating Time-Mix + Feature-Mix residual MLP blocks) + Polyak EMA + highway linear skip + exact 24h persistence skip. |

---

## Quick Start (CLI)

```bash
uv run atmos model
uv run atmos model --family baseline
uv run --extra deep atmos model --family deep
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
