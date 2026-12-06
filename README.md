<div align="center">

<img src="assets/atmos-natural-logo.svg" alt="Atmos Logo" width="420" />

### Autonomous Multi-Metric Weather & AQI Forecasting System

[![Project Status](https://img.shields.io/badge/status-active--development-orange?style=for-the-badge)](https://github.com/cmd-HMN/atmos-forecast)
[![Python Version](https://img.shields.io/badge/python-3.12%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](pyproject.toml)
[![Package Manager](https://img.shields.io/badge/managed%20by-uv-DE5FE9?style=for-the-badge&logo=uv&logoColor=white)](https://github.com/astral-sh/uv)
[![LangGraph](https://img.shields.io/badge/agentic%20layer-LangGraph-2F4F4F?style=for-the-badge)](https://github.com/langchain-ai/langgraph)
[![Hopsworks](https://img.shields.io/badge/feature%20store-Hopsworks-00A699?style=for-the-badge)](https://www.hopsworks.ai)
[![License: MIT](https://img.shields.io/badge/license-MIT-green?style=for-the-badge)](LICENSE)

<br/>

**atmos** is an end-to-end machine learning system that predicts six weather and air-quality metrics 24 hours ahead, guided by an autonomous LangGraph agent reasoning layer.

[Quick Start](#quick-start) • [Timeline](#timeline)

</div>

---

## Quick Start

### 1. Prerequisites
- Python `>= 3.12`
- [uv](https://github.com/astral-sh/uv) (recommended) or `pip`

### 2. Installation

Clone the repository and install dependencies:

```bash
git clone git@github.com:cmd-HMN/atmos-forecast.git
cd atmos-forecast

# Create virtual environment and sync dependencies with uv
uv sync
```

### 3. Configure Credentials

*(To be configured)*

### 4. Running Locally

```bash
# Run hourly ingestion step
uv run python -m atmos.features.ingest

# Trigger model training benchmark
uv run python -m atmos.models.train

# Launch agent cycle
uv run python -m atmos.agents.graph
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
- [2026-11-21](https://github.com/cmd-HMN/atmos-forecast/commit/b4f085657dd0f5d4634318d0824d4c1bc1e62329) - **Feat:** centralize schema, expand weather/AQI metrics, and add test suite
- [2026-11-17](https://github.com/cmd-HMN/atmos-forecast/commit/5499ad60faffb61bb99ba95f611ddaa27f2570a2) - **Feat:** implement automated Open-Meteo ingestion pipeline, CLI, and daily CI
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
