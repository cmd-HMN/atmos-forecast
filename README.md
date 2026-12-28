<div align="center">

<img src="assets/atmos-natural-logo.svg" alt="Atmos Logo" width="420" />

### Autonomous Multi-Metric Weather & AQI Forecasting System

[![Live App](https://img.shields.io/badge/live%20app-weather.hafiz--muhammad--noor.site-111111?logo=vercel&logoColor=white)](https://weather.hafiz-muhammad-noor.site)
[![Technical Report](https://img.shields.io/badge/technical%20report-PDF-B31B1B?logo=readthedocs&logoColor=white)](reports/report.pdf)
[![Status](https://img.shields.io/badge/status-live%20v1.0.0-brightgreen)](https://github.com/cmd-HMN/atmos-forecast/releases/tag/v1.0.0)
[![Python](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Next.js](https://img.shields.io/badge/dashboard-Next.js%2016-000000?logo=nextdotjs&logoColor=white)](dashboard/README.md)
[![uv](https://img.shields.io/badge/managed%20by-uv-DE5FE9?logo=uv&logoColor=white)](https://github.com/astral-sh/uv)
[![Polars](https://img.shields.io/badge/polars-2.1%2B-CD792C?logo=polars&logoColor=white)](https://pola.rs)
[![LangGraph](https://img.shields.io/badge/agentic%20layer-LangGraph-2F4F4F)](https://github.com/langchain-ai/langgraph)
[![Hopsworks](https://img.shields.io/badge/feature%20store-Hopsworks-00A699)](https://www.hopsworks.ai)
[![Tests](https://img.shields.io/badge/tests-151%20passed-0A9EDC?logo=pytest&logoColor=white)](tests/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

</div>

---

**atmos** (AgentWeather) is an end-to-end machine learning and agentic forecasting system that predicts six weather and air-quality metrics **24 hours ahead** (`AQI`, `temp`, `humidity`, `uv_index`, `wind_speed`, and 2-stage `rain_mm`) for Lahore, Pakistan — served through a live **[Next.js Web Dashboard](https://weather.hafiz-muhammad-noor.site)**, backed by Open-Meteo, Hopsworks Feature Store, a pluggable `ModelRegistry` (`baseline`, `statistical`, `deep`, `gbdt`, and `hybrid` families), an isolated `tools/` layer, and a 4-node LangGraph `agents/` pipeline that publishes live briefings to [`reports/`](reports/README.md).

> **Live App:** [weather.hafiz-muhammad-noor.site](https://weather.hafiz-muhammad-noor.site)
>
> **Technical Report:** [reports/report.pdf](reports/report.pdf) — full system architecture, leakage-free feature pipeline, 22-model 5-family benchmark study, SLSQP hybrid blending, and agentic drift-retraining documentation.

Contents

- [Live Web App](#live-web-app)
- [More About Atmos](#more-about-atmos)
    - [Architecture](#architecture)
    - [Modules](#modules)
- [Installation](#installation)
    - [From Source](#from-source)
    - [Configuration](#configuration)
- [Getting Started](#getting-started)
    - [Unified CLI](#unified-cli)
    - [Python API](#python-api)
    - [Dashboard (Next.js)](#dashboard-nextjs)
- [Benchmarks](#benchmarks)
- [Testing & Linting](#testing--linting)
- [Resources](#resources)
- [Timeline](#timeline)
- [Data Source and License](#data-source-and-license)
- [Author](#author)

---

## Live Web App

Explore live forecasts, model benchmarks, and agent telemetry at **[weather.hafiz-muhammad-noor.site](https://weather.hafiz-muhammad-noor.site)** (`dashboard/`):

https://github.com/user-attachments/assets/eb9a61d4-8e9c-424c-888f-0b46514d165d

- **Next.js 16 App Router with SSR & SEO:** Server-rendered initial hydration (`revalidate = 60`), dynamic Open Graph image, JSON-LD structured data, sitemap, robots, web manifest, and Vercel Analytics.
- **24-Hour Forecasts & Actuals:** Interactive 12-to-12 forecast chart with observed actuals overlay, hourly forecast strip, and model family switcher (`auto`, `baseline`, `statistical`, `deep`, `gbdt`, `hybrid`).
- **Worldwide Location Search:** Defaults to the Lahore ML forecast and supports live Open-Meteo geocoding and weather/AQI forecasts for any location worldwide.
- **Metric-Aware Controls & Adaptive UI:** Per-metric unit switching (AQI `US`/`EU`, temp `°C`/`°F`, wind `km/h`/`mph`, rain `mm`/`in`), time-of-day skyline lighting, skeleton loaders, and lazy-loaded **Models & Metrics**, **EDA & Explainability** (SHAP/LIME + 19 EDA charts), and **Agents** tabs.
- **Private Space Proxy:** Next.js Route Handlers proxy `/api/*` and `/assets/*` to the private HuggingFace Space server-side so `HF_TOKEN` is never exposed to the browser.

See [dashboard/README.md](dashboard/README.md) for local setup and Vercel deployment details.

---

## More About Atmos

### Architecture

![Atmos Architecture](assets/architecture.png)

- **Single public gateway (`atmos`):** Both CLI users (`uv run atmos ...`) and LangGraph tools (`from atmos import data, eda, preprocess, model`) access the system strictly through `atmos`.
- **Leakage-free by construction:** Chronological `train` / `val` / `test` splits with 48-hour embargo gaps, train-only `StandardScaler` (`scalers.json`), train-only Yeo-Johnson lambdas (`yeojohnson_lambdas.json`), and automated leakage checks.
- **Four synchronized dataset variants:** `tab_raw` (trees), `tab_scaled` (linear/ridge), `seq_*.npz` (72h LSTM tensors), and `series_*.parquet` (SARIMAX/Prophet with Fourier harmonics).
- **Live HuggingFace Space, Watchdog & GitHub Report Sync:** `cron-job.org` (backed by `.github/workflows/hf_trigger.yml` and `scripts/trigger_hf_space.sh` wake-and-trigger watchdog) pings `POST /api/trigger/hourly` and `POST /api/trigger/daily` on the private HuggingFace Space (`api/`), which syncs live data, models, and ledgers with Hopsworks and automatically commits updated [`reports/README.md`](reports/README.md) + `reports/latest_forecast.png` back to GitHub `main` (`[skip ci]`).
- **Live Next.js Dashboard (`dashboard/`):** Hosted on Vercel at [weather.hafiz-muhammad-noor.site](https://weather.hafiz-muhammad-noor.site), proxying `/api/*` and `/assets/*` server-side to the HuggingFace Space.

### Modules

- [`atmos/`](atmos/) — unified public Python API and CLI gateway
- [`common/`](common/) — shared config loader, logging, Rich progress/ETA helpers, and exceptions
- [`data/`](data/README.md) — Open-Meteo historical/live ingestion, schema, Hopsworks sync, and JSONL ledgers
- [`eda/`](eda/README.md) — automated exploratory analysis, drift checks, and 19 diagnostic charts
- [`preprocessing/`](preprocessing/README.md) — 4-stage leakage-free feature engineering and dataset exports
- [`model/`](model/README.md) — `ModelRegistry` (`baseline`, `statistical`, `deep`, `gbdt`, `hybrid`), champion selector, and SHAP/LIME explainability
- [`tools/`](tools/README.md) — isolated LangGraph agent tools backed strictly by `atmos`
- [`agents/`](agents/README.md) — 4-node LangGraph orchestration (`forecast -> alert -> drift -> report`)
- [`api/`](api/README.md) — FastAPI + Gradio service deployed on HuggingFace Spaces
- [`dashboard/`](dashboard/README.md) — Next.js 16 App Router live web app deployed on Vercel
- [`reports/`](reports/README.md) — latest auto-published daily weather report, 2×3 forecast chart, and full [technical report PDF](reports/report.pdf)

---

## Installation

### From Source

Prerequisites: Python `3.12+`, git, and [uv](https://github.com/astral-sh/uv) (recommended).

```bash
git clone https://github.com/cmd-HMN/atmos-forecast.git
cd atmos-forecast
uv sync                 # baseline, statistical, gbdt, API, and agents
uv sync --extra deep    # optional: adds PyTorch for deep + hybrid_k4_v1_hybrid
```

### Configuration

Copy the sample configuration and create `.env` with your API credentials:

```bash
cp sample.config.yaml config.yaml
```

```env
OMT=your_open_meteo_api_key_optional
HOPS=your_hopsworks_api_key_optional
GROQ_API_KEY=your_groq_api_key_optional
GROQ_MODEL=openai/gpt-oss-20b
```

---

## Getting Started

### Unified CLI

```bash
# First-time local setup (no Hopsworks required): fetch 4-year archive + live hours from Open-Meteo
uv run atmos data history
uv run atmos data live

# Or sync existing raw & live datasets from Hopsworks (requires HOPS in .env)
uv run atmos data pull

# Run exploratory data analysis (19 charts + eda/README.md)
uv run atmos eda

# Run 4-stage preprocessing (log1p + train-fit Yeo-Johnson + preprocessing/README.md)
uv run atmos preprocess --skew-method both

# Train/evaluate registered models, select champion, and render model/README.md
uv run atmos model
uv run atmos model --eval-only --norich

# Run 4-node LangGraph agents (Forecast -> Alert -> Drift -> Weather Report)
uv run atmos agents --trigger daily --no-llm
uv run atmos agents --trigger hourly --pull-ledger --push
uv run atmos agents --trigger daily --pull-ledger --push --retrain-on-drift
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

### Dashboard (Next.js)

Start the local FastAPI backend from the repository root:

```bash
ATMOS_SKIP_BOOTSTRAP=true uv run uvicorn api.app:app --host 127.0.0.1 --port 7860
```

Then configure `dashboard/.env.local` (`HF_SPACE_URL=http://127.0.0.1:7860`, `HF_TOKEN=`) and start the dashboard:

```bash
cd dashboard
npm install
npm run dev
```

Open `http://localhost:3000`. To proxy a private HuggingFace Space instead, set `HF_SPACE_URL` and `HF_TOKEN` in `dashboard/.env.local`. See [dashboard/README.md](dashboard/README.md) for full details.

---

## Benchmarks

Every registered model (22 models across `baseline`, `statistical`, `deep`, `gbdt`, and `hybrid` families) is evaluated on the chronological `test` split against a **24-hour Persistence Baseline** (`y_hat(t+24) = x(t)`). Active validation-selected global champion (`family="auto"`): **`hybrid_k4_v1_hybrid`** (`hybrid` family — Greedy `K=4` SLSQP blend of `deep_ensemble_v6_seq` + `xgb_v1_tab_raw` + `linear_v2_tab_scaled` + `fourier_ols_v1_series`, **`+18.58%` Test / `+18.74%` Val**, 9/9 KPIs, `4.9 KB` artifact), alongside `hybrid_top6_v1_hybrid` (`+18.61%` Test), `hybrid_cpu5_v1_hybrid` (`+18.22%` Test, PyTorch-free), GBDT champion **`gbdt_blend_v1_tab_raw`** (`+16.61%` Test, 9/9 KPIs), Deep champion `deep_ensemble_v6_seq` (`+16.03%`), Statistical champion `fourier_ridge_v2_tab_scaled` (`+16.00%`), and Baseline champion `linear_v4_tab_scaled` (`+13.99%`).

| Target | 24h Persistence RMSE | Best Registered Model | Best Test RMSE | Reduction |
| --- | ---: | --- | ---: | ---: |
| `y_aqi` | 28.995 | `linear_v2_tab_scaled` (`hybrid_k4`: 23.071) | **23.065** | **-20.5%** |
| `y_temp` | 1.952 | `hybrid_cpu5_v1_hybrid` (`hybrid_top6`: 1.764, `hybrid_k4`: 1.772) | **1.762** | **-9.7%** |
| `y_humidity` | 9.963 | `hybrid_k4_v1_hybrid` | **8.528** | **-14.4%** |
| `y_uv_index` | 0.509 | `hybrid_top6_v1_hybrid` (`hybrid_k4`: 0.425, `gbdt_blend`: 0.428) | **0.423** | **-16.9%** |
| `y_wind_speed` | 1.070 | `hybrid_top6_v1_hybrid` (`gbdt_blend`: 0.862, `hybrid_k4`: 0.865) | **0.844** | **-21.1%** |
| `y_wind_u` | 1.546 | `hybrid_top6_v1_hybrid` (`hybrid_k4`: 1.245) | **1.242** | **-19.7%** |
| `y_wind_v` | 1.298 | `hybrid_cpu5_v1_hybrid` (`hybrid_k4`: 1.003) | **1.000** | **-23.0%** |
| `y_raining` | 0.319 | `hybrid_k4_v1_hybrid` | **0.236** | **-26.1%** |
| `y_rain_wet_mm` | 2.062 | `fourier_ols_v1_series` (`hybrid_k4`: 1.670) | **1.657** | **-19.6%** |

Full leaderboard tables, sanity gates, and charts are in [model/README.md](model/README.md).

---

## Testing & Linting

```bash
# Run unit test suite (151 tests, including tools/ isolation, deep sequence & FastAPI tests)
uv run pytest

# Lint & format Python files
ruff check --exclude "*.ipynb" .
ruff format --check --exclude "*.ipynb" .

# Static type checking
uvx pyright --pythonpath .venv/bin/python atmos common data eda model preprocessing tools agents api tests

# Dashboard typecheck & production build
cd dashboard && npm run typecheck && npm run build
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
- [2026-12-26](https://github.com/cmd-HMN/atmos-forecast/commit/281c8a8800418fae766d803928e854e222be41d3) - **Feat:** add EDA/XAI tab and live agent telemetry
- [2026-12-25](https://github.com/cmd-HMN/atmos-forecast/commit/808ed6f3dbce1d8df85f139fb4087eb6d9b120b7) - **Feat:** cache per-family forecasts in dataset/predictions and sync to Hopsworks
- [2026-12-25](https://github.com/cmd-HMN/atmos-forecast/commit/63a92ea11898407ace56d8cd2575bc6809c6bf54) - **Feat:** add hybrid/GBDT UI support and adaptive drift severity routing
- [2026-12-25](https://github.com/cmd-HMN/atmos-forecast/commit/3a98af01bdbf775a9aa068c939febcec30ca6f6a) - **Feat:** wire GBDT and adaptive hybrid drift retraining into API and drift tools
- [2026-12-25](https://github.com/cmd-HMN/atmos-forecast/commit/ea6fcf16a4aebb25a5e21ba07a3dc9ce8ef587dd) - **Feat:** add GBDT and cross-family SLSQP hybrid forecasting families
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

## References & Research Literature

### Data Sources & Physical Reanalysis
- **Open-Meteo APIs:** [Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) · [Air Quality API](https://open-meteo.com/en/docs/air-quality-api) · [Terms / CC BY 4.0](https://open-meteo.com/en/terms) · Zippenfenig (2023), [Zenodo Software Citation](https://doi.org/10.5281/zenodo.7970649)
- **ERA5 Global Reanalysis:** Hersbach et al. (2020), *The ERA5 Global Reanalysis*, QJRMS — [DOI](https://doi.org/10.1002/qj.3803)
- **CAMS Atmospheric Composition:** Inness et al. (2019), *The CAMS Reanalysis of Atmospheric Composition*, ACP — [Open Access Page](https://acp.copernicus.org/articles/19/3515/2019/) · [PDF](https://acp.copernicus.org/articles/19/3515/2019/acp-19-3515-2019.pdf)
- **US EPA AQI Scale:** [AirNow AQI Basics](https://www.airnow.gov/aqi/aqi-basics/)

### Forecasting Fundamentals & Statistical Models
- **FPP3 (3rd ed.):** Hyndman & Athanasopoulos — [Simple Forecasting Benchmarks](https://otexts.com/fpp3/toolbox.html#sec-simple-methods) · [Time Series Cross-Validation](https://otexts.com/fpp3/toolbox.html#sec-tscv)
- **Prophet:** Taylor & Letham (2017/2018), *Forecasting at Scale* — [PeerJ Preprints](https://peerj.com/preprints/3190.html) · [The American Statistician DOI](https://doi.org/10.1080/00031305.2017.1380080)
- **NeuralProphet:** Triebe et al. (2021), *NeuralProphet: Explainable Forecasting at Scale* — [arXiv:2111.15397](https://arxiv.org/abs/2111.15397)

### GBDT & Tabular Forecasting
- **LightGBM:** Ke et al. (2017), *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*, NeurIPS — [Paper](https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html)
- **XGBoost:** Chen & Guestrin (2016), *XGBoost: A Scalable Tree Boosting System* — [arXiv:1603.02754](https://arxiv.org/abs/1603.02754)
- **GBRT vs. Deep Learning:** Elsayed et al. (2021), *Do We Really Need Deep Learning Models for Time Series Forecasting?* — [arXiv:2101.02118](https://arxiv.org/abs/2101.02118) · [PDF](https://arxiv.org/pdf/2101.02118.pdf)

### Deep Sequence Architectures
- **LSTM:** Hochreiter & Schmidhuber (1997), *Long Short-Term Memory*, Neural Computation — [DOI](https://doi.org/10.1162/neco.1997.9.8.1735)
- **GRU:** Cho et al. (2014), *Learning Phrase Representations using RNN Encoder-Decoder* — [arXiv:1406.1078](https://arxiv.org/abs/1406.1078)
- **N-BEATS:** Oreshkin et al. (2020), *N-BEATS: Neural Basis Expansion Analysis for Interpretable Time Series Forecasting* — [arXiv:1905.10437](https://arxiv.org/abs/1905.10437)
- **TFT:** Lim et al. (2021), *Temporal Fusion Transformers for Interpretable Multi-Horizon Time Series Forecasting* — [arXiv:1912.09363](https://arxiv.org/abs/1912.09363)
- **DLinear:** Zeng et al. (2023), *Are Transformers Effective for Time Series Forecasting?* — [arXiv:2205.13504](https://arxiv.org/abs/2205.13504)
- **PatchTST:** Nie et al. (2023), *A Time Series is Worth 64 Words: Long-Term Forecasting with Transformers* — [arXiv:2211.14730](https://arxiv.org/abs/2211.14730)
- **iTransformer:** Liu et al. (2024), *iTransformer: Inverted Transformers Are Effective for Time Series Forecasting* — [arXiv:2310.06625](https://arxiv.org/abs/2310.06625)

### Air-Quality Domain Studies & Benchmark Datasets
- **Lahore / Open-Meteo AQI Benchmark:** Gondal, Qudous, & Farhan (2025), *Beyond the Hype: Comparing Lightweight and Deep Learning Models for Air Quality Forecasting* — [arXiv:2512.09076](https://arxiv.org/abs/2512.09076) · [PDF](https://arxiv.org/pdf/2512.09076.pdf)
- **Lahore AQI with Prophet:** Waqas et al. (2024), *Time Series Forecasting of Air Quality Index in Lahore with Facebook Prophet*, IJSRST — [Article](https://ijsrst.com/home/article/view/IJSRST2411598)
- **CNN-LSTM PM2.5 Forecasting:** *Air Quality PM2.5 Index Prediction Model Based on CNN-LSTM* (2025) — [arXiv:2508.11215](https://arxiv.org/abs/2508.11215) · [PDF](https://arxiv.org/pdf/2508.11215.pdf)
- **Related Public Benchmarks:** [UCI Beijing PM2.5 Data](https://archive.ics.uci.edu/dataset/381/beijing+pm2+5+data) · [Kaggle Air Pollution LSTM](https://www.kaggle.com/datasets/rupakroy/lstm-datasets-multivariate-univariate) · [Kaggle Air Quality in India (2015–2020)](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india) · [Kaggle Jena Climate](https://www.kaggle.com/datasets/mnassrib/jena-climate)

---

## Data Source and License

Data is sourced from [Open-Meteo](https://open-meteo.com/), licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). Code in this repository is licensed under the [MIT License](LICENSE).

---

## Author

Hafiz Muhammad Noor · [GitHub](https://github.com/cmd-HMN) · [Website](https://hafiz-muhammad-noor.site)
