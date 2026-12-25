<div align="center">

<img src="assets/atmos-natural-logo.svg" alt="Atmos Logo" width="420" />

### Autonomous Multi-Metric Weather & AQI Forecasting System

[![Status](https://img.shields.io/badge/status-active--development-orange)](https://github.com/cmd-HMN/atmos-forecast)
[![Python](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![uv](https://img.shields.io/badge/managed%20by-uv-DE5FE9?logo=uv&logoColor=white)](https://github.com/astral-sh/uv)
[![Polars](https://img.shields.io/badge/polars-2.1%2B-CD792C?logo=polars&logoColor=white)](https://pola.rs)
[![LangGraph](https://img.shields.io/badge/agentic%20layer-LangGraph-2F4F4F)](https://github.com/langchain-ai/langgraph)
[![Hopsworks](https://img.shields.io/badge/feature%20store-Hopsworks-00A699)](https://www.hopsworks.ai)
[![Tests](https://img.shields.io/badge/tests-140%20passed-0A9EDC?logo=pytest&logoColor=white)](tests/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

</div>

---

**atmos** (AgentWeather) is an end-to-end machine learning and agentic forecasting system that predicts six weather and air-quality metrics **24 hours ahead** (`AQI`, `temp`, `humidity`, `uv_index`, `wind_speed`, and 2-stage `rain_mm`) for Lahore, Pakistan, backed by Open-Meteo, Hopsworks Feature Store, a pluggable `ModelRegistry`, an isolated `tools/` layer, and a 4-node LangGraph `agents/` pipeline that publishes live briefings to [`reports/`](reports/README.md).

Contents

- [More About Atmos](#more-about-atmos)
    - [Architecture](#architecture)
    - [Modules](#modules)
- [Installation](#installation)
    - [From Source](#from-source)
    - [Configuration](#configuration)
- [Getting Started](#getting-started)
    - [Unified CLI](#unified-cli)
    - [Python API](#python-api)
- [Benchmarks](#benchmarks)
- [Testing & Linting](#testing--linting)
- [Resources](#resources)
- [Timeline](#timeline)
- [Data Source and License](#data-source-and-license)
- [Author](#author)

---

## More About Atmos

### Architecture

![Atmos Architecture](assets/architecture.png)

- **Single public gateway (`atmos`):** Both CLI users (`uv run atmos ...`) and LangGraph tools (`from atmos import data, eda, preprocess, model`) access the system strictly through `atmos`.
- **Leakage-free by construction:** Chronological `train` / `val` / `test` splits with 48-hour embargo gaps, train-only `StandardScaler` (`scalers.json`), train-only Yeo-Johnson lambdas (`yeojohnson_lambdas.json`), and automated leakage checks.
- **Four synchronized dataset variants:** `tab_raw` (trees), `tab_scaled` (linear/ridge), `seq_*.npz` (72h LSTM tensors), and `series_*.parquet` (SARIMAX/Prophet with Fourier harmonics).
- **Live HuggingFace Space & GitHub Report Sync:** `cron-job.org` pings `POST /api/trigger/hourly` and `POST /api/trigger/daily` on the HuggingFace Space (`api/`), which syncs live data + ledgers with Hopsworks and automatically commits updated [`reports/README.md`](reports/README.md) + `reports/latest_forecast.png` back to GitHub `main` (`[skip ci]`).

### Modules

- [`atmos/`](atmos/)
- [`common/`](common/)
- [`data/`](data/README.md)
- [`eda/`](eda/README.md)
- [`preprocessing/`](preprocessing/README.md)
- [`model/`](model/README.md)
- [`tools/`](tools/README.md)
- [`agents/`](agents/README.md)
- [`api/`](api/README.md)

---

## Installation

### From Source

Prerequisites: Python `3.12+`, git, and [uv](https://github.com/astral-sh/uv) (recommended).

```bash
git clone git@github.com:cmd-HMN/atmos-forecast.git
cd atmos-forecast
uv sync
```

### Configuration

Copy the sample configuration and create `.env` with your API credentials:

```bash
cp sample.config.yaml config.yaml
```

```env
OMT=your_open_meteo_api_key_optional
HOPS=your_hopsworks_api_key
GROQ_API_KEY=your_groq_api_key_optional
GROQ_MODEL=openai/gpt-oss-20b
```

---

## Getting Started

### Unified CLI

```bash
# Sync raw & live datasets from Hopsworks or fetch live hour from Open-Meteo
uv run atmos data pull
uv run atmos data live

# Run exploratory data analysis (19 charts + eda/README.md)
uv run atmos eda

# Run 4-stage preprocessing (log1p + train-fit Yeo-Johnson + preprocessing/README.md)
uv run atmos preprocess --skew-method both

# Train/evaluate registered models, select champion, and render model/README.md
uv run atmos model
uv run atmos model --eval-only --norich

# Run 4-node LangGraph agents (Forecast -> Alert -> Drift -> Weather Report)
uv run atmos agents --trigger hourly --pull-ledger --push
uv run atmos agents --trigger daily --pull-ledger --push --retrain-on-drift
uv run atmos agents --trigger daily --noreport --no-llm
```

Every subcommand supports `--help` and `--norich` (plain stdout without Rich progress bars). Full logs with tracebacks are written to `log/`.

### Python API

```python
from atmos import agents, data, eda, model, preprocess

data.pull_dataset(subdirs=["raw", "live"])
data.live()

eda.run_eda(skip_plots=True, write_readme=False)
preprocess.run_preprocessing(skew_method="both", skip_plots=True)

result = model.run_models(family="baseline", eval_only=True)
print(result["champion"]["registry_key"], result["champion"]["mean_rmse_gain_pct"])

state = agents.run_agents(trigger="daily", use_llm=True)
print(state.get("report_path"))
```

---

## Benchmarks

Every registered model is evaluated on the chronological `test` split against a **24-hour Persistence Baseline** (`y_hat(t+24) = x(t)`). Active global champion (`family="auto"`): **`fourier_ridge_v2_tab_scaled`** (`statistical` family — `+16.02%` Test / `+16.15%` Val, 9/9 KPIs), matched on Test by the Deep Learning champion **`deep_ensemble_v5_seq`** (`deep` family — `+16.02%` Test / `+15.77%` Val, 9/9 KPIs, new records on `y_wind_speed`, `y_uv_index`, `y_raining`), ahead of `prophet_exog_v2_tab_scaled` (`+14.39%`) and baseline champion `linear_v4_tab_scaled` (`+14.05%`).

| Target | 24h Persistence RMSE | Best Registered Model | Best Test RMSE | Reduction |
| --- | ---: | --- | ---: | ---: |
| `y_aqi` | 28.455 | `linear_v2_tab_scaled` (`prophet_exog_v2`: 23.026) | **22.514** | **-20.9%** |
| `y_temp` | 1.972 | `fourier_ridge_v2_tab_scaled` | **1.796** | **-8.9%** |
| `y_humidity` | 9.978 | `linear_v3_tab_scaled` | **8.605** | **-13.8%** |
| `y_uv_index` | 0.515 | `prophet_exog_v2_tab_scaled` | **0.453** | **-12.0%** |
| `y_wind_speed` | 1.079 | `linear_v4_tab_scaled` | **0.943** | **-12.6%** |
| `y_wind_u` | 1.549 | `fourier_ols_v1_series` | **1.266** | **-18.3%** |
| `y_wind_v` | 1.309 | `fourier_ridge_v2_tab_scaled` | **1.026** | **-21.6%** |
| `y_raining` | 0.322 | `fourier_ridge_v2_tab_scaled` / `prophet_exog_v2` | **0.244** | **-24.3%** |
| `y_rain_wet_mm` | 2.077 | `fourier_ols_v1_series` / `prophet_v1_series` | **1.667** | **-19.7%** |

Full leaderboard tables, sanity gates, and charts are in [model/README.md](model/README.md).

---

## Testing & Linting

```bash
# Run unit test suite (140 tests, including tools/ isolation, deep sequence & FastAPI tests)
uv run pytest

# Lint & format Python files
ruff check --exclude "*.ipynb" .
ruff format --check --exclude "*.ipynb" .

# Static type checking
uvx pyright --pythonpath .venv/bin/python atmos common data eda model preprocessing tools agents api tests
```

---

## Resources

- [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api)
- [Open-Meteo Weather Forecast API](https://open-meteo.com/en/docs)
- [Open-Meteo Air Quality API](https://open-meteo.com/en/docs/air-quality-api)
- [US EPA Air Quality Index (AQI) Technical Assistance](https://www.airnow.gov/aqi/aqi-basics/)
- [Hopsworks Feature Store](https://www.hopsworks.ai/)
- [LangGraph Documentation](https://langchain-ai.github.io/langgraph/)
- [Polars Documentation](https://docs.pola.rs/)

---

## Timeline

<details>
<summary><b>Project Timeline</b></summary>

<!-- TIMELINE:START -->
- [2026-12-25](https://github.com/cmd-HMN/atmos-forecast/commit/b86123e0794ac47999564d1574dddbefe6fda627) - **Feat:** migrate to Next.js App Router with SSR, SEO, skeleton loader, and Vercel Analytics
- [2026-12-25](https://github.com/cmd-HMN/atmos-forecast/commit/4b9a303efc038876d03d94aed1a008b7babbc05a) - **Feat:** proxy private HF Space, redesign sidebar, and refresh forecast views
- [2026-12-25](https://github.com/cmd-HMN/atmos-forecast/commit/447d1ea9b0450ef5e1a2eaac4c8019dd35455d73) - **Feat:** add monochrome AgentWeather dashboard and HF CORS support
- [2026-12-24](https://github.com/cmd-HMN/atmos-forecast/commit/bfc0e127a2bc8fd271696b51181bc457a6e30ef5) - **Feat:** log per-model and per-member training durations
- [2026-12-24](https://github.com/cmd-HMN/atmos-forecast/commit/5a961acf517e241d9bce5ef7636ddadbf4dabb44) - **Feat:** wire deep model family into API/agents, CI/drift retraining, and fix Lahore location config
- [2026-12-24](https://github.com/cmd-HMN/atmos-forecast/commit/fd9e5cf6c41df3b68c116c4b615e49b1a99c62c0) - **Feat:** add HuggingFace Space wake-and-trigger script and watchdog workflow
- [2026-12-24](https://github.com/cmd-HMN/atmos-forecast/commit/b1ea210391b5f6a750896d7d0a4ebeb048173307) - **Feat:** promote PyTorch deep learning sequence family, enforce val-only selection, and harden API/trigger safety
- [2026-12-19](https://github.com/cmd-HMN/atmos-forecast/commit/14b95156e62e73a5ed14625da3d7010caecf74d2) - **Feat:** promote FourierRidge v2 (+16.02%) and ProphetExog v2 (+14.39%) with auto-champion inference and HF Space serving
- [2026-12-19](https://github.com/cmd-HMN/atmos-forecast/commit/abaa3da2845d05be0a6c716404084642a8a6327c) - **Feat:** auto-sync generated reports to GitHub and update READMEs
- [2026-12-19](https://github.com/cmd-HMN/atmos-forecast/commit/52acf0dfaa15cb801751010b5cbca421a3380719) - **Feat:** add HuggingFace Space FastAPI backend, Gradio entrypoint, and auto-deploy workflow
- [2026-12-18](https://github.com/cmd-HMN/atmos-forecast/commit/8f4bbf451abfbd16b016f96f12ee8c80d1995b27) - **Feat:** add statistical model family (Fourier OLS and Prophet) with registry integration and README benchmarks
- [2026-12-18](https://github.com/cmd-HMN/atmos-forecast/commit/d9638947b2a96fd70720073f5e368a41bec3d988) - **Feat:** add model-agnostic SHAP/LIME explainability package, notebook, charts, and empty-CSV guard
- [2026-12-12](https://github.com/cmd-HMN/atmos-forecast/commit/ce7d5f60a481398931120783474c860a24488704) - **Feat:** add --noreport flag for text-only agent briefings
- [2026-12-12](https://github.com/cmd-HMN/atmos-forecast/commit/c8eea52ac0876e089a89d30a68bc18fff5a953bb) - **Feat:** enforce validation-only champion promotion gate
- [2026-12-11](https://github.com/cmd-HMN/atmos-forecast/commit/b2bffdbd857b1d893782bfcc7ba9444256194066) - **Feat:** add live 24h hourly forecast curve, 2x3 chart, and exact metric units
- [2026-12-11](https://github.com/cmd-HMN/atmos-forecast/commit/79fbbdf1136dfcd5e64ed494b331c024abb7f4fc) - **Feat:** persist daily weather reports to ledger/latest.md and switch agent workflows to workflow_dispatch
- [2026-12-11](https://github.com/cmd-HMN/atmos-forecast/commit/b9448f5710e3adfdbd1596b4ab78f35425a1c59f) - **Feat:** add hourly/daily agent workflows and gate retraining on model drift
- [2026-12-10](https://github.com/cmd-HMN/atmos-forecast/commit/435b71d15efec155cd304d4e1cf4b062fc4fd0eb) - **Feat:** add LangGraph weather agent graph, Groq client, and CLI
- [2026-12-09](https://github.com/cmd-HMN/atmos-forecast/commit/f522076578972c22d7b3dd66ec3e311e457a297f) - **Feat:** complete drift, alert, report, and LLM fallback tools
- [2026-12-09](https://github.com/cmd-HMN/atmos-forecast/commit/54762fc08ae3d94daefdfb920c38eddc5745701a) - **Feat:** add live data and model drift checks with atmos.eda exports
- [2026-12-08](https://github.com/cmd-HMN/atmos-forecast/commit/fc58068b1e38db9d33c1c3762d53216c7fdd2e18) - **Feat:** wire forecast champion loading and 24h inference tools
- [2026-12-08](https://github.com/cmd-HMN/atmos-forecast/commit/e0309a6bfb79b4558ef17826f5164c411f7c95dd) - **Feat:** add champion inference helpers and atmos.model exports
- [2026-12-08](https://github.com/cmd-HMN/atmos-forecast/commit/9f011e00191247ad52439b2438b843814022102e) - **Feat:** add isolated LangGraph agent tools layer backed by atmos API and atmos.data
- [2026-12-08](https://github.com/cmd-HMN/atmos-forecast/commit/996c3599ed9c53fcbdd87e0ebfabe701fb79fa58) - **Feat:** add JSONL ledger storage backend and atmos.data exports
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

## Data Source and License

Data is sourced from [Open-Meteo](https://open-meteo.com/), licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). Code in this repository is licensed under the [MIT License](LICENSE).

---

## Author

Hafiz Muhammad Noor · [GitHub](https://github.com/cmd-HMN) · [Website](https://hafiz-muhammad-noor.site)
