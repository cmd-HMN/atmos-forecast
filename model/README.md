<div align="center">

# AgentWeather Model Registry & Baseline Benchmark

Extensible model registry, leakage-free CV & training runner, automated champion selection, and persistence benchmark comparison for 24-hour weather and AQI forecasting.

![Python](https://img.shields.io/badge/python-3.12+-3776AB?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.9+-F7931E?logo=scikit-learn&logoColor=white)
![Models](https://img.shields.io/badge/registered-4%20models-11557C)
![Champion](https://img.shields.io/badge/champion-linear_v4_tab_scaled-1b9e77)
![Hopsworks](https://img.shields.io/badge/storage-Hopsworks-00A699)

</div>

---

*Generated dynamically on **2026-12-06 12:34 UTC** from the live model registry run.*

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

| Model | Family | Dataset | Mean RMSE Gain | KPIs Beaten | `y_aqi` | `y_temp` | `y_humidity` | `y_uv_index` | `y_wind_speed` | `y_wind_u` | `y_wind_v` | `y_raining` | `y_rain_wet_mm` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `persistence_24h` | `reference` | `tab_raw` | 0.0% | 0/9 | 28.4554 | 1.9722 | 9.9783 | 0.515 | 1.0789 | 1.5486 | 1.3091 | 0.3221 | 2.0767 |
| `linear_v1_tab_raw` | `baseline` | `tab_raw` | 2.83% | 7/9 | 25.1952 | 1.916 | 9.2504 | 0.5188 | 0.9532 | 1.343 | 1.1028 | 0.4858 | 1.771 |
| `linear_v2_tab_scaled` | `baseline` | `tab_scaled` | 13.1% | 9/9 | 22.514 | 1.8604 | 8.7212 | 0.4579 | 0.9471 | 1.295 | 1.0693 | 0.3137 | 1.7 |
| `linear_v3_tab_scaled` | `baseline` | `tab_scaled` | 13.23% | 9/9 | 23.1422 | 1.8566 | 8.6054 | 0.459 | 1.0071 | 1.2831 | 1.0272 | 0.304 | 1.6834 |
| `linear_v4_tab_scaled` | `baseline` | `tab_scaled` | 14.05% | 9/9 | 23.4524 | 1.804 | 8.6599 | 0.4567 | 0.943 | 1.2831 | 1.0272 | 0.304 | 1.6834 |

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
uv run model
uv run model --family baseline
uv run model --models linear_v2_tab_scaled linear_v4_tab_scaled
uv run model --eval-only
uv run model --push
uv run model --skip-plots --no-readme --norich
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

Artifacts automatically save to `models/<family>/<name>_<version>_<dataset_variant>.pkl`, run through `ChampionSelector` sanity gates, and appear on the leaderboard and `model/README.md`.
