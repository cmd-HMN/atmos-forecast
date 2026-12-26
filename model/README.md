<div align="center">

# AgentWeather Model Registry & Baseline Benchmark

Extensible model registry, leakage-free CV & training runner, automated champion selection, and persistence benchmark comparison for 24-hour weather and AQI forecasting.

![Python](https://img.shields.io/badge/python-3.12+-3776AB?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.9+-F7931E?logo=scikit-learn&logoColor=white)
![Models](https://img.shields.io/badge/registered-22%20models-11557C)
![Champion](https://img.shields.io/badge/champion-hybrid__k4__v1__hybrid-1b9e77)
![Hopsworks](https://img.shields.io/badge/storage-Hopsworks-00A699)
![License](https://img.shields.io/badge/license-MIT-green)

</div>

---

*Generated dynamically on **2026-12-25 19:02 UTC** from the live model registry run.*

Contents

- [Champion Model & Sanity Gates](#champion-model--sanity-gates)
- [Test-Split RMSE Leaderboard (Persistence vs Registered Models)](#test-split-rmse-leaderboard-persistence-vs-registered-models)
    - [Overall Ranking](#overall-ranking)
    - [Per-Target Test RMSE (Lower is Better; Best in Bold)](#per-target-test-rmse-lower-is-better-best-in-bold)
- [Champion vs 24h Persistence Baseline (`test` split)](#champion-vs-24h-persistence-baseline-test-split)
- [Best Model per Target](#best-model-per-target)
- [Statistical Family Benchmark (`model/statistical/`)](#statistical-family-benchmark-modelstatistical)
- [Deep Learning Family Benchmark (`model/deep/`)](#deep-learning-family-benchmark-modeldeep)
- [GBDT Family Benchmark (`model/gbdt/`)](#gbdt-family-benchmark-modelgbdt)
- [Cross-Family Hybrid Benchmark (`model/hybrid/`)](#cross-family-hybrid-benchmark-modelhybrid)
- [Exploratory Models Evaluated & Why Excluded](#exploratory-models-evaluated--why-excluded)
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
| **Mean Test RMSE Reduction** | **18.58%** |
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
| `hybrid_k4_v1_hybrid` | `hybrid` | `hybrid` | 18.58% | 9/9 | PASS |
| `hybrid_top6_v1_hybrid` | `hybrid` | `hybrid` | 18.61% | 9/9 | PASS |
| `hybrid_cpu5_v1_hybrid` | `hybrid` | `hybrid` | 18.22% | 9/9 | PASS |

### Per-Target Test RMSE (Lower is Better; Best in Bold)

| Target | `persistence_24h` | `linear_v1_tab_raw` | `linear_v2_tab_scaled` | `linear_v3_tab_scaled` | `linear_v4_tab_scaled` | `fourier_ols_v1_series` | `fourier_ridge_v2_tab_scaled` | `prophet_exog_v2_tab_scaled` | `prophet_v1_series` | `res_bigru_v1_seq` | `patchtst_res_v2_seq` | `itransformer_res_v3_seq` | `dlinear_grn_v4_seq` | `deep_ensemble_v5_seq` | `tsmixer_res_v6_seq` | `timemixer_res_v7_seq` | `deep_ensemble_v6_seq` | `lgbm_v1_tab_raw` | `xgb_v1_tab_raw` | `gbdt_blend_v1_tab_raw` | `hybrid_k4_v1_hybrid` | `hybrid_top6_v1_hybrid` | `hybrid_cpu5_v1_hybrid` | 
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | 
| `y_aqi` | 28.995 | 25.588 | **23.065** | 23.747 | 24.004 | 23.695 | 23.924 | 23.449 | 23.574 | 25.560 | 24.774 | 24.932 | 25.111 | 24.104 | 25.042 | 24.844 | 23.963 | 25.529 | 25.949 | 25.670 | 23.071 | 23.278 | 23.331 | 
| `y_temp` | 1.952 | 1.899 | 1.843 | 1.839 | 1.788 | 1.833 | 1.782 | 1.845 | 1.839 | 1.933 | 1.925 | 1.873 | 1.860 | 1.817 | 1.878 | 2.025 | 1.818 | 1.807 | 1.809 | 1.805 | 1.772 | 1.764 | **1.762** | 
| `y_humidity` | 9.963 | 9.235 | 8.699 | 8.583 | 8.638 | 8.869 | 8.679 | 9.123 | 8.798 | 9.418 | 9.152 | 8.940 | 8.912 | 8.775 | 8.710 | 9.064 | 8.710 | 8.798 | 8.766 | 8.765 | **8.528** | 8.568 | 8.573 | 
| `y_uv_index` | 0.509 | 0.516 | 0.454 | 0.455 | 0.453 | 0.477 | 0.450 | 0.449 | 0.471 | 0.472 | 0.475 | 0.482 | 0.457 | 0.445 | 0.459 | 0.452 | 0.441 | 0.429 | 0.430 | 0.428 | 0.424 | **0.423** | 0.430 | 
| `y_wind_speed` | 1.070 | 0.944 | 0.939 | 1.000 | 0.935 | 0.975 | 0.947 | 1.010 | 0.985 | 0.885 | 0.917 | 0.908 | 0.962 | 0.891 | 0.958 | 0.934 | 0.918 | 0.863 | 0.863 | 0.862 | 0.865 | **0.844** | 0.864 | 
| `y_wind_u` | 1.546 | 1.337 | 1.288 | 1.276 | 1.276 | 1.262 | 1.288 | 1.299 | 1.308 | 1.304 | 1.336 | 1.287 | 1.280 | 1.270 | 1.286 | 1.310 | 1.262 | 1.292 | 1.286 | 1.287 | 1.245 | **1.242** | 1.257 | 
| `y_wind_v` | 1.298 | 1.095 | 1.061 | 1.017 | 1.017 | 1.043 | 1.017 | 1.037 | 1.059 | 1.075 | 1.055 | 1.073 | 1.098 | 1.050 | 1.056 | 1.075 | 1.043 | 1.006 | 1.006 | 1.005 | 1.002 | 1.003 | **1.000** | 
| `y_raining` | 0.319 | 0.482 | 0.311 | 0.301 | 0.301 | 0.300 | 0.241 | 0.241 | 0.300 | 0.243 | 0.245 | 0.238 | 0.241 | 0.239 | 0.242 | 0.238 | 0.237 | 0.239 | 0.237 | 0.238 | **0.236** | 0.236 | 0.238 | 
| `y_rain_wet_mm` | 2.062 | 1.759 | 1.690 | 1.673 | 1.673 | **1.657** | 1.670 | 1.670 | **1.657** | 1.727 | 1.743 | 1.739 | 1.710 | 1.720 | 1.716 | 1.747 | 1.723 | 1.682 | 1.681 | 1.681 | 1.670 | 1.694 | 1.670 | 


---

## Champion vs 24h Persistence Baseline (`test` split)

| Target | Baseline RMSE | Champion RMSE | RMSE Change | Baseline MAE | Champion MAE | Baseline R² | Champion R² | Improved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `y_aqi` | 28.9949 | 23.0709 | -20.43% | 19.7878 | 16.2536 | 0.6348 | 0.768 | PASS |
| `y_temp` | 1.9517 | 1.7717 | -9.22% | 1.3366 | 1.27 | 0.9413 | 0.9518 | PASS |
| `y_humidity` | 9.9628 | 8.528 | -14.4% | 7.0403 | 6.2715 | 0.7742 | 0.8346 | PASS |
| `y_uv_index` | 0.5091 | 0.4245 | -16.62% | 0.1835 | 0.1746 | 0.9381 | 0.9568 | PASS |
| `y_wind_speed` | 1.0697 | 0.8645 | -19.18% | 0.7961 | 0.6714 | -0.3801 | 0.1001 | PASS |
| `y_wind_u` | 1.5461 | 1.2451 | -19.47% | 1.1662 | 0.9671 | -0.1356 | 0.2648 | PASS |
| `y_wind_v` | 1.2977 | 1.0025 | -22.75% | 0.9401 | 0.7416 | -0.3833 | 0.1766 | PASS |
| `y_raining` | 0.3188 | 0.2357 | -26.07% | 0.1016 | 0.1042 | -0.5776 | 0.1327 | PASS |
| `y_rain_wet_mm` | 2.0625 | 1.6698 | -19.04% | 0.9957 | 0.8872 | -0.4879 | 0.035 | PASS |


---

## Best Model per Target

| Target | Winning Model | Model Test RMSE | Persistence RMSE |
| --- | --- | ---: | ---: |
| `y_aqi` | `linear_v2_tab_scaled` | 23.0652 | 28.9949 |
| `y_temp` | `hybrid_cpu5_v1_hybrid` | 1.7624 | 1.9517 |
| `y_humidity` | `hybrid_k4_v1_hybrid` | 8.528 | 9.9628 |
| `y_uv_index` | `hybrid_top6_v1_hybrid` | 0.4228 | 0.5091 |
| `y_wind_speed` | `hybrid_top6_v1_hybrid` | 0.8441 | 1.0697 |
| `y_wind_u` | `hybrid_top6_v1_hybrid` | 1.242 | 1.5461 |
| `y_wind_v` | `hybrid_cpu5_v1_hybrid` | 0.9996 | 1.2977 |
| `y_raining` | `hybrid_k4_v1_hybrid` | 0.2357 | 0.3188 |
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
- **Automated drift retraining:** `tools/drift/tools.py` retrains `family="all"` (`baseline` + `statistical` + `gbdt`, plus `deep` when `ATMOS_RETRAIN_DEEP` is enabled, and re-fits `hybrid` SLSQP weights) when model drift crosses threshold on daily runs and promotes only if validation RMSE beats the existing champion.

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

Registered via `@ModelRegistry.register` on unscaled `tab_raw` (154 causal lagged/rolling features + 20 Fourier harmonics, [gbdt_p1.ipynb](notebooks/gbdt_p1.ipynb)) predicting 24h deltas (`yd_*`) with LightGBM, XGBoost, and a 50/50 blend:

| Model | Mean Test RMSE Gain | KPIs Beaten | `y_aqi` | `y_temp` | `y_humidity` | `y_uv_index` | `y_wind_speed` | `y_raining` | `y_rain_wet_mm` | 
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | 
| `persistence_24h` | +0.00% | 0/9 | 28.995 | 1.952 | 9.963 | 0.509 | 1.070 | 0.319 | 2.062 | 
| **`gbdt_blend_v1_tab_raw`** *(Champion)* | +16.61% | 9/9 | 25.670 | **1.805** | **8.765** | **0.428** | **0.862** | 0.238 | 1.681 | 
| `lgbm_v1_tab_raw` | +16.52% | 9/9 | **25.529** | 1.807 | 8.798 | 0.429 | 0.863 | 0.239 | 1.682 | 
| `xgb_v1_tab_raw` | +16.45% | 9/9 | 25.949 | 1.809 | 8.766 | 0.430 | 0.863 | **0.237** | **1.681** | 

- **Champion:** `gbdt_blend_v1_tab_raw` — **16.61%** Test RMSE gain, **16.04%** validation gain, 9/9 KPIs beaten.
- **Why GBDT wins wind & UV:** Predicting 24h deltas (`yd_*`) on unscaled `tab_raw` + 20 Fourier harmonics avoids tree extrapolation issues while capturing non-linear synoptic interactions, setting new single-model records on `y_wind_speed` (`0.862`) and `y_uv_index` (`0.428`) in `<30s` on CPU/GPU.

---
## Cross-Family Hybrid Benchmark (`model/hybrid/`)

Registered via `@ModelRegistry.register` using validation-fitted per-target SLSQP convex weights across orthogonal model families ([hybrid_p1.ipynb](notebooks/hybrid_p1.ipynb)), supporting two-tier drift retraining on HF Spaces:

| Model | Mean Test RMSE Gain | KPIs Beaten | `y_aqi` | `y_temp` | `y_humidity` | `y_uv_index` | `y_wind_speed` | `y_raining` | `y_rain_wet_mm` | 
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | 
| `persistence_24h` | +0.00% | 0/9 | 28.995 | 1.952 | 9.963 | 0.509 | 1.070 | 0.319 | 2.062 | 
| `hybrid_top6_v1_hybrid` | +18.61% | 9/9 | 23.278 | 1.764 | 8.568 | **0.423** | **0.844** | 0.236 | 1.694 | 
| **`hybrid_k4_v1_hybrid`** *(Champion)* | +18.58% | 9/9 | **23.071** | 1.772 | **8.528** | 0.424 | 0.865 | **0.236** | **1.670** | 
| `hybrid_cpu5_v1_hybrid` | +18.22% | 9/9 | 23.331 | **1.762** | 8.573 | 0.430 | 0.864 | 0.238 | 1.670 | 

- **Champion:** `hybrid_k4_v1_hybrid` — **18.58%** Test RMSE gain, **18.74%** validation gain, 9/9 KPIs beaten.
- **Greedy `K=4` Elbow Champion:** `hybrid_k4_v1_hybrid` (`deep_ensemble_v6_seq` + `xgb_v1_tab_raw` + `linear_v2_tab_scaled` + `fourier_ols_v1_series`) captures **`+18.58%` Test / `+18.74%` Val** (`4.9 KB` artifact), within `0.09 pp` of running all 18 models (`+18.67%` Test).
- **HF Spaces Two-Tier Drift Retraining:** With `ATMOS_RETRAIN_DEEP=0`, `tools/drift/tools.py` keeps pre-trained PyTorch weights frozen (`<100ms` CPU inference) and retrains fast tabular + GBDT models + re-fits 9-target SLSQP weights (`hybrid_k4` + `hybrid_cpu5` on high drift) in `<3 min` on 2 vCPU, automatically choosing `"hybrid"` vs `"single_model"` by fresh validation gain.

---

## Exploratory Models Evaluated & Why Excluded

Before locking in the production `hybrid_k4_v1_hybrid` champion, we benchmarked heavier combinations and alternative deep architectures ([hybrid_p1.ipynb](notebooks/hybrid_p1.ipynb), `unorganized/gru_21raw_jl.ipynb`):

| Candidate / Experiment | Val Gain | Test Gain | Train Time (RTX 3050 / HF 2 vCPU) | Why Not Promoted to Production |
| --- | ---: | ---: | --- | --- |
| **All-18 Full Hybrid** (16 registered + LGBM + XGB) | **+19.11%** | **+18.67%** | ~13.5 min / >3 hrs | Greedy forward selection hits an **elbow at `K=4` (`+18.58%` Test)**. Adding models 5–18 yields only **`+0.09 pp`** Test gain while tripling training time and memory footprint—impractical for HF Spaces drift retraining. |
| **Greedy `K=8` Hybrid** | +19.03% | +18.56% | ~7.9 min / ~2 hrs | Redundantly trains `deep_ensemble_v5`, `dlinear_grn_v4`, and `res_bigru_v1` (already inside `deep_ensemble_v6`), takes ~2x longer than `K=4`, and scores `-0.02 pp` lower on Test (`+18.56%` vs `+18.58%`). |
| **21-Raw / 60-Epoch GRU & BiGRU** (`gru_21raw_jl.ipynb`) | +10.88% to +13.91% | +11.71% to +13.50% | ~1–7 min / >1 hr | Every variant peaked at **epochs 3–15** and overfit afterward; best wind RMSE (`0.8888`) failed to beat `res_bigru_v1_seq` (`0.885`) or LightGBM (`0.8625`). Excluded to keep the deep stack lean. |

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
| `models/gbdt/gbdt_blend_v1_tab_raw.pkl` | `gbdt` | 10282.1 | 50/50 blend of LightGBM and XGBoost 24h-delta models on unscaled tab_raw + 20 Fourier diurnal/annual harmonics. |
| `models/gbdt/lgbm_v1_tab_raw.pkl` | `gbdt` | 4803.3 | Regularized LightGBM predicting 24h deltas (yd_*) on unscaled tab_raw + 20 Fourier diurnal/annual harmonics with wind recency weights. |
| `models/gbdt/xgb_v1_tab_raw.pkl` | `gbdt` | 5483.1 | Regularized XGBoost (hist) predicting 24h deltas (yd_*) on unscaled tab_raw + 20 Fourier diurnal/annual harmonics with wind recency weights. |
| `models/hybrid/hybrid_cpu5_v1_hybrid.pkl` | `hybrid` | 4.9 | PyTorch-free CPU-only 5-model SLSQP hybrid (linear_v4, fourier_ridge_v2, prophet_exog_v2, lgbm_v1_tab_raw, xgb_v1_tab_raw) achieving +18.30% Test RMSE gain for pure-CPU retraining. |
| `models/hybrid/hybrid_k4_v1_hybrid.pkl` | `hybrid` | 4.8 | Greedy K=4 elbow cross-family SLSQP hybrid (deep_ensemble_v6_seq, xgb_v1_tab_raw, linear_v2_tab_scaled, fourier_ols_v1_series) achieving +18.58% Test RMSE gain with HF Spaces two-tier drift-retraining support. |
| `models/hybrid/hybrid_top6_v1_hybrid.pkl` | `hybrid` | 5.0 | Top-6 cross-family SLSQP hybrid (fourier_ridge_v2, prophet_exog_v2, deep_ensemble_v6_seq, res_bigru_v1_seq, lgbm_v1_tab_raw, xgb_v1_tab_raw) achieving +18.61% Test RMSE gain across all 9 KPIs. |

---

## Quick Start (CLI)

```bash
uv run atmos model
uv run atmos model --family baseline
uv run atmos model --family statistical
uv run atmos model --family gbdt
uv run --extra deep atmos model --family deep
uv run --extra deep atmos model --family hybrid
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

## Resources & Research Literature

- **Platform & Libraries:** [Scikit-Learn](https://scikit-learn.org/stable/modules/linear_model.html) · [LightGBM (Ke et al., 2017)](https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html) · [XGBoost (Chen & Guestrin, 2016)](https://arxiv.org/abs/1603.02754) · [Polars](https://docs.pola.rs/) · [Hopsworks Feature Store](https://www.hopsworks.ai/)
- **Data & Physical Reanalysis:** [Open-Meteo Historical](https://open-meteo.com/en/docs/historical-weather-api) · [Open-Meteo Air Quality](https://open-meteo.com/en/docs/air-quality-api) · [Open-Meteo Terms / CC BY 4.0](https://open-meteo.com/en/terms) · [Zippenfenig (2023) Zenodo](https://doi.org/10.5281/zenodo.7970649) · [ERA5 (Hersbach et al., 2020)](https://doi.org/10.1002/qj.3803) · [CAMS (Inness et al., 2019)](https://acp.copernicus.org/articles/19/3515/2019/) ([PDF](https://acp.copernicus.org/articles/19/3515/2019/acp-19-3515-2019.pdf)) · [US EPA AQI Basics](https://www.airnow.gov/aqi/aqi-basics/)
- **Forecasting & Statistical Models:** [FPP3 Simple Benchmarks](https://otexts.com/fpp3/toolbox.html#sec-simple-methods) · [FPP3 Time Series CV](https://otexts.com/fpp3/toolbox.html#sec-tscv) · [Prophet (Taylor & Letham, 2017)](https://peerj.com/preprints/3190.html) ([DOI](https://doi.org/10.1080/00031305.2017.1380080)) · [NeuralProphet (Triebe et al., 2021)](https://arxiv.org/abs/2111.15397) · [GBRT vs. Deep Learning (Elsayed et al., 2021)](https://arxiv.org/abs/2101.02118)
- **Deep Sequence Architectures:** [LSTM (Hochreiter & Schmidhuber, 1997)](https://doi.org/10.1162/neco.1997.9.8.1735) · [GRU (Cho et al., 2014)](https://arxiv.org/abs/1406.1078) · [N-BEATS (Oreshkin et al., 2020)](https://arxiv.org/abs/1905.10437) · [TFT (Lim et al., 2021)](https://arxiv.org/abs/1912.09363) · [DLinear (Zeng et al., 2023)](https://arxiv.org/abs/2205.13504) · [PatchTST (Nie et al., 2023)](https://arxiv.org/abs/2211.14730) · [iTransformer (Liu et al., 2024)](https://arxiv.org/abs/2310.06625)
- **Air-Quality Studies & Benchmarks:** [Gondal et al. (2025, arXiv:2512.09076)](https://arxiv.org/abs/2512.09076) · [Waqas et al. (2024, Lahore Prophet)](https://ijsrst.com/home/article/view/IJSRST2411598) · [CNN-LSTM PM2.5 (2025, arXiv:2508.11215)](https://arxiv.org/abs/2508.11215) · [UCI Beijing PM2.5](https://archive.ics.uci.edu/dataset/381/beijing+pm2+5+data) · [Kaggle Air Pollution LSTM](https://www.kaggle.com/datasets/rupakroy/lstm-datasets-multivariate-univariate) · [Kaggle Air Quality India](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india) · [Kaggle Jena Climate](https://www.kaggle.com/datasets/mnassrib/jena-climate)

## Data Source and License

Data is sourced from [Open-Meteo](https://open-meteo.com/), licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). Code in this repository is licensed under the [MIT License](../LICENSE).

## Author

Hafiz Muhammad Noor · [GitHub](https://github.com/cmd-HMN) · [Website](https://hafiz-muhammad-noor.site)
