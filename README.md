<div align="center">

<img src="assets/atmos-natural-logo.svg" alt="Atmos Logo" width="420" />

### Autonomous Multi-Metric Weather & AQI Forecasting System

[![Status](https://img.shields.io/badge/status-active--development-orange?style=for-the-badge)](https://github.com/cmd-HMN/atmos-forecast)
[![Python](https://img.shields.io/badge/python-3.12%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](pyproject.toml)
[![uv](https://img.shields.io/badge/managed%20by-uv-DE5FE9?style=for-the-badge&logo=uv&logoColor=white)](https://github.com/astral-sh/uv)
[![Polars](https://img.shields.io/badge/polars-2.1%2B-CD792C?style=for-the-badge&logo=polars&logoColor=white)](https://pola.rs)
[![LangGraph](https://img.shields.io/badge/agentic%20layer-LangGraph-2F4F4F?style=for-the-badge)](https://github.com/langchain-ai/langgraph)
[![Hopsworks](https://img.shields.io/badge/feature%20store-Hopsworks-00A699?style=for-the-badge)](https://www.hopsworks.ai)
[![Tests](https://img.shields.io/badge/tests-101%20passing-1b9e77?style=for-the-badge)](tests/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green?style=for-the-badge)](LICENSE)

<br/>

**atmos** is an end-to-end machine learning and agentic forecasting system that predicts weather and air-quality metrics **24 hours ahead** for Lahore, Pakistan (`AQI`, `temp`, `humidity`, `uv_index`, `wind_speed`, and 2-stage `rain_mm`), backed by Hopsworks Feature Store, a pluggable `ModelRegistry`, and an isolated `tools/` layer for a 4-agent LangGraph graph.

[Architecture](#architecture) • [Modules](#modules) • [Quick Start](#quick-start) • [Python API](#python-api) • [Benchmarks](#benchmarks) • [Development](#development) • [Timeline](#timeline)

</div>

---

## Architecture

```mermaid
flowchart LR
    OM[Open-Meteo API] --> DATA[data/<br/>History, Live & Hopsworks Sync]
    DATA --> EDA[eda/<br/>Quality, MSTL, ACF/PACF, Drift]
    DATA --> PREP[preprocessing/<br/>UTC Snap, Yeo-Johnson/log1p, 48h-Gap Splits]
    PREP --> MODEL[model/<br/>ModelRegistry, Baselines v1-v4, ChampionSelector]
    DATA & EDA & PREP & MODEL --> ATMOS[atmos/<br/>Unified Python API & CLI]
    ATMOS --> TOOLS[tools/<br/>Isolated Forecast, Alert, Report, Drift Tools]
    TOOLS --> GRAPH[LangGraph Agents<br/>Forecast -> Alert -> Drift -> Report]
```

- **Single public gateway (`atmos`):** Both human CLI users (`uv run atmos ...`) and LangGraph tools (`from atmos import data, eda, preprocess, model`) interact through `atmos`, keeping internal modules decoupled and independently testable.
- **Leakage-free by construction:** Strict chronological `train` / `val` / `test` splits with 48-hour embargo gaps, train-only `StandardScaler` (`scalers.json`), train-only Yeo-Johnson lambdas (`yeojohnson_lambdas.json`), and automated temporal leakage assertions.
- **Four synchronized dataset variants:** `tab_raw` (tree ensembles), `tab_scaled` (linear/ridge), `seq_*.npz` (72-hour LSTM tensors), and `series_*.parquet` (SARIMAX/Prophet with Fourier harmonics).

---

## Modules

| Package | Responsibility | Documentation |
| --- | --- | --- |
| **`atmos/`** | Unified lazy Python API (`from atmos import ...`) and single user-facing CLI (`uv run atmos`). | [atmos/__init__.py](atmos/__init__.py) |
| **`common/`** | Shared YAML config loader, `ETATracker` Rich/plain progress bar, Jinja2 README generator, structured logging, and exception hierarchy. | [common/__init__.py](common/__init__.py) |
| **`data/`** | Open-Meteo archive & live hourly fetchers, schema validation, ISO-8601 timezone normalization, and Hopsworks REST dataset sync (`pull` / `push`). | [data/README.md](data/README.md) |
| **`eda/`** | Automated exploratory data analysis: physical bounds, rolling-MAD spikes, Yeo-Johnson vs `log1p`, MSTL (24h + 168h), ACF/PACF, ADF/KPSS, leakage audit, and PSI drift (19 charts). | [eda/README.md](eda/README.md) |
| **`preprocessing/`** | 4-stage pipeline: UTC `:15` snapping, parity checks, wind vectors, `log1p` & train-fit Yeo-Johnson, causal lags (`1..48h`), `t+24h` targets, 48h-embargo splits, and 6 hard verification checks (12 charts). | [preprocessing/README.md](preprocessing/README.md) |
| **`model/`** | `BaseModel` ABC, pluggable `ModelRegistry` (`model/registry/`), linear baselines v1–v4 (`models/baseline/*.pkl`), `ChampionSelector` with sanity gates, and leaderboard charts. | [model/README.md](model/README.md) |
| **`tools/`** | Isolated LangGraph agent tool layer (`common`, `forecast`, `alert`, `report`, `drift`) importing strictly from `atmos`, with deterministic 6-metric hazard rules and `.md` prompt templates. | [tools/README.md](tools/README.md) |

---

## Quick Start

### 1. Prerequisites & Installation

- Python `>= 3.12`
- [uv](https://github.com/astral-sh/uv)

```bash
git clone git@github.com:cmd-HMN/atmos-forecast.git
cd atmos-forecast
uv sync
```

### 2. Configuration & Credentials

Copy the sample configuration and create a `.env` file with your API keys:

```bash
cp sample.config.yaml config.yaml
```

```env
OMT=your_open_meteo_api_key_optional
HOPS=your_hopsworks_api_key
```

### 3. Unified CLI (`uv run atmos`)

```bash
# Sync raw & live datasets from Hopsworks (or fetch fresh from Open-Meteo)
uv run atmos data pull
uv run atmos data live

# Run full EDA, generate 19 charts and eda/README.md
uv run atmos eda

# Run 4-stage preprocessing (log1p + train-fit Yeo-Johnson) and generate preprocessing/README.md
uv run atmos preprocess --skew-method both

# Train/evaluate registered models, pick champion, and generate model/README.md
uv run atmos model
uv run atmos model --eval-only --norich
```

Every subcommand supports `--help` and `--norich` (plain stdout without Rich progress bars). Full logs with tracebacks are written to `log/`.

---

## Python API

All pipeline modules are exposed lazily through `atmos` (fast import, zero eager heavy dependencies):

```python
from atmos import data, eda, model, preprocess

# 1. Data ingestion & Hopsworks sync
data.pull_dataset(subdirs=["raw", "live"])
data.live()

# 2. Exploratory Data Analysis
eda.run_eda(skip_plots=True, write_readme=False)

# 3. Leakage-free preprocessing
preprocess.run_preprocessing(skew_method="both", skip_plots=True)

# 4. Model training, evaluation & champion selection
result = model.run_models(family="baseline", eval_only=True)
print(result["champion"]["registry_key"], result["champion"]["mean_rmse_gain_pct"])
```

---

## Benchmarks

Every registered model is benchmarked on the chronological `test` split against a **24-hour Persistence Baseline** (`y_hat(t+24) = x(t)`). Current linear baseline champion: **`linear_v4_tab_scaled`** (Delta `RidgeCV` + 48h-gap `TimeSeriesSplit` + wind recency weights + physical bounds clipping), beating persistence on **9/9 KPI targets** with **+14.05%** mean Test RMSE reduction.

| Target | 24h Persistence RMSE | Best Baseline Model | Best Test RMSE | Reduction |
| --- | ---: | --- | ---: | ---: |
| `y_aqi` | 28.455 | `linear_v2_tab_scaled` | **22.514** | **-20.9%** |
| `y_temp` | 1.972 | `linear_v4_tab_scaled` | **1.804** | **-8.5%** |
| `y_humidity` | 9.978 | `linear_v3_tab_scaled` | **8.605** | **-13.8%** |
| `y_uv_index` | 0.515 | `linear_v4_tab_scaled` | **0.457** | **-11.3%** |
| `y_wind_speed` | 1.079 | `linear_v4_tab_scaled` | **0.943** | **-12.6%** |
| `y_wind_u` | 1.549 | `linear_v3_tab_scaled` / `v4` | **1.283** | **-17.1%** |
| `y_wind_v` | 1.309 | `linear_v3_tab_scaled` / `v4` | **1.027** | **-21.5%** |
| `y_raining` | 0.322 | `linear_v3_tab_scaled` / `v4` | **0.304** | **-5.6%** |
| `y_rain_wet_mm` | 2.077 | `linear_v3_tab_scaled` / `v4` | **1.683** | **-18.9%** |

See [model/README.md](model/README.md) for full leaderboard tables, sanity gates, and charts.

---

## Development

```bash
# Run full unit test suite (101 tests, including tools/ isolation check)
uv run pytest

# Lint & format all Python files
ruff check --exclude "*.ipynb" .
ruff format --check --exclude "*.ipynb" .

# Static type checking
uvx pyright --pythonpath .venv/bin/python atmos common data eda model preprocessing tools tests
```

---

<details>
<summary><b>Timeline</b></summary>

<!-- TIMELINE:START -->
- [2026-12-06](https://github.com/cmd-HMN/atmos-forecast/commit/a8714b013ec0ff569d46abaaca2080998859f402) - **Feat:** add unified atmos Python API package and consolidated CLI entrypoint
- [2026-12-06](https://github.com/cmd-HMN/atmos-forecast/commit/021e0f3b5964c43fb189086c441edc4bf5995900) - **Feat:** build modular model package with extensible registry, linear baselines v1–v4, champion selector, and CLI
- [2026-12-06](https://github.com/cmd-HMN/atmos-forecast/commit/e613040fff1d4d595aac16859897fc07d17968a2) - **Feat:** add ETATracker progress bars, --norich mode, and instant CLI startup
- [2026-12-06](https://github.com/cmd-HMN/atmos-forecast/commit/cbc6cb119d7719c8addcc6f8e49891723159e437) - **Feat:** modularize EDA and preprocessing pipelines with train-fit, Hopsworks sync, and CLI UX
- [2026-11-22](https://github.com/cmd-HMN/atmos-forecast/commit/4c30b27bf360aeb953d350a97e095e07609ebae4) - **Feat:** add fallback to prev_day on incomplete hourly runs
- [2026-11-21](https://github.com/cmd-HMN/atmos-forecast/commit/76f41995bd877851d289c00a8d862d0f4d76be4f) - **Feat:** add hourly live ingestion and 24h dataset formatting
- [2026-11-21](https://github.com/cmd-HMN/atmos-forecast/commit/b4f085657dd0f5d4634318d89423c4f61ed9e33) - **Feat:** centralize schema, expand weather/AQI metrics, and add test suite
- [2026-11-17](https://github.com/cmd-HMN/atmos-forecast/commit/5499ad60faffb61bb99ba95f11ddaa27f2570a2) - **Feat:** implement automated Open-Meteo ingestion pipeline, CLI, and daily CI
- [2026-11-14](https://github.com/cmd-HMN/atmos-forecast/commit/3892aa47ff9ab6bef248492bf0ac663c61ed9e33) - **Setup:** initialize atmos configuration, documentation, and automated t…
<!-- TIMELINE:END -->

</details>

---

## License

Distributed under the MIT License. See [LICENSE](LICENSE) for details.

---

<div align="center">
<sub>Crafted for 10Pearls SHINE Internship Cohort 10 (2026).</sub>
</div>
