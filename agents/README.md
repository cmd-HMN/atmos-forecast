<div align="center">

# AgentWeather LangGraph Agents

Four-node LangGraph orchestration layer (**Forecast**, **Alert**, **Drift**, **Weather Report**) sharing a single `AgentState` persisted in the Forecast Ledger.

![Python](https://img.shields.io/badge/python-3.12+-3776AB?logo=python&logoColor=white)
![Orchestration](https://img.shields.io/badge/graph-LangGraph-2F4F4F)
![LLM](https://img.shields.io/badge/LLM-Groq%20%2B%20Fallback-1b9e77)
![License](https://img.shields.io/badge/license-MIT-green)

</div>

---

All four agents run as nodes inside one compiled LangGraph `StateGraph`. Nodes call only [`tools/`](../tools/README.md) (never internal ML/data modules). Alert and Weather Report nodes use Groq when `GROQ_API_KEY` is configured and fall back deterministically otherwise, logging every call to `dataset/ledger/agent_calls.jsonl`.

Contents

- [Graph Flow](#graph-flow)
- [Quick Start](#quick-start)
- [Package Layout](#package-layout)
- [Resources](#resources)
- [Data Source and License](#data-source-and-license)
- [Author](#author)

---

## Graph Flow

![AgentWeather LangGraph Flow](../assets/agents-graph.png)

## Quick Start

```bash
# Hourly run (generates report only if a hazard alert triggers)
uv run atmos agents --trigger hourly

# Daily run (always generates report + 2x3 chart) with Hopsworks ledger sync and model-drift retraining
uv run atmos agents --trigger daily --pull-ledger --push --retrain-on-drift

# Text-only dry run without Groq calls or file writes (plain stdout via --norich)
uv run atmos agents --trigger daily --no-llm --noreport --norich
```

```python
from atmos import agents

state = agents.run_agents(trigger="daily", use_llm=True)
print(state["forecast_metrics"], state.get("report_path"))
```

## Package Layout

- `agents/state.py` — shared `AgentState` schema and target-to-metric mapper.
- `agents/llm.py` — Groq REST client (`make_groq_llm_fn`, default `openai/gpt-oss-20b`) using `GROQ_API_KEY`.
- `agents/display.py` — live Rich tagged stage output (`[SYNC]`, `[FORECAST]`, `[ALERT]`, `[DRIFT]`, `[REPORT]`, `[DONE]`) and `--norich` plain fallback.
- `agents/nodes/forecast.py` — loads champion model, predicts live 24h hourly curve (`inference_*.parquet`), appends to Forecast Ledger.
- `agents/nodes/alert.py` — checks 6 fixed hazard rules and drafts 3-audience alerts.
- `agents/nodes/drift.py` — runs same-month data drift + live model drift checks, alerts team, computes `drift_severity` (`"high"` vs `"moderate"`), and retrains tabular/GBDT + adaptive hybrid SLSQP weights (`hybrid_k4` + `hybrid_cpu5` on high drift, selecting single-model vs hybrid by validation gain) when `--retrain-on-drift` is set.
- `agents/nodes/report.py` — writes news-style briefing (`reports/README.md`, `reports/latest_forecast.png`, `dataset/ledger/reports.jsonl`), or prints text only with `--noreport`.
- `agents/graph.py` — compiles the LangGraph `StateGraph` with transient `ETATracker` progress and exposes `run_agents()`.
- `agents/cli/parser.py` — `uv run atmos agents` CLI entrypoint.

---

## Resources

- [LangGraph Documentation](https://langchain-ai.github.io/langgraph/)
- [Groq API Documentation](https://console.groq.com/docs/quickstart)
- [Hopsworks Feature Store](https://www.hopsworks.ai/)
- [Open-Meteo API Documentation](https://open-meteo.com/en/docs)

## Data Source and License

Data is sourced from [Open-Meteo](https://open-meteo.com/), licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). Code in this repository is licensed under the [MIT License](../LICENSE).

## Author

Hafiz Muhammad Noor · [GitHub](https://github.com/cmd-HMN) · [Website](https://hafiz-muhammad-noor.site)
