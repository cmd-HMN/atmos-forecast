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

```text
START -> forecast -> alert -> drift -> [daily OR new alert?] -> weather_report -> END
                                                             \-> END
```

## Quick Start

```bash
# Hourly run (generates report only if a hazard alert triggers)
uv run atmos agents --trigger hourly

# Daily run (always generates report) with Hopsworks ledger sync
uv run atmos agents --trigger daily --pull-ledger --push

# Deterministic dry run without external LLM calls
uv run atmos agents --trigger daily --no-llm
```

```python
from atmos import agents

state = agents.run_agents(trigger="daily", use_llm=True)
print(state["forecast_metrics"], state.get("report_path"))
```

## Package Layout

- `agents/state.py` — shared `AgentState` schema and target-to-metric mapper.
- `agents/llm.py` — Groq REST client (`make_groq_llm_fn`) using `GROQ_API_KEY`.
- `agents/nodes/forecast.py` — loads champion model, predicts 24h KPIs, appends to Forecast Ledger.
- `agents/nodes/alert.py` — checks 6 fixed hazard rules and drafts 3-audience alerts.
- `agents/nodes/drift.py` — runs live data + model drift checks, alerts team, optionally retrains.
- `agents/nodes/report.py` — writes news-style weather report under `reports/`.
- `agents/graph.py` — compiles the LangGraph `StateGraph` and exposes `run_agents()`.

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
