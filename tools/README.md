<div align="center">

# AgentWeather Tools Layer

Isolated LangGraph agent tool layer for Forecast, Alert, Weather Report, and Drift agents, backed strictly by the public `atmos` Python API.

![Python](https://img.shields.io/badge/python-3.12+-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/agentic%20layer-LangGraph-2F4F4F)
![Isolation](https://img.shields.io/badge/imports-atmos%20only-1b9e77)
![License](https://img.shields.io/badge/license-MIT-green)

</div>

---

The `tools` package exposes typed, deterministic Python functions and Markdown prompt templates for the four LangGraph agents (**Forecast**, **Alert**, **Weather Report**, and **Drift**). Every module imports strictly from `atmos`, enforced by an AST isolation test in `tests/tools/test_tools.py`. LLM calls default to deterministic fallbacks until an `llm_fn` (e.g. Groq) is injected by the agent brain.

Contents

- [Isolation Rule](#isolation-rule)
- [Quick Start](#quick-start)
- [Tool Status Matrix](#tool-status-matrix)
- [Resources](#resources)
- [Data Source and License](#data-source-and-license)
- [Author](#author)

---

## Isolation Rule

Every module under `tools/` imports **strictly from `atmos`** (`from atmos import data, eda, preprocess, model, load_yaml_config`) — never directly from `data.*`, `eda.*`, `preprocessing.*`, `model.*`, or `common.*`.

## Quick Start

```python
from tools.alert import check_hazards, draft_audience_alerts
from tools.drift import (
    alert_team_on_drift,
    check_live_data_drift,
    check_live_model_drift,
)
from tools.forecast import predict_24h_forecast, save_forecast_to_ledger
from tools.report import generate_weather_report, save_weather_report

# 1. Forecast: run champion model on latest processed row
forecast = predict_24h_forecast()

# 2. Alert: deterministic hazard rules + audience alert draft (fallback or injected llm_fn)
hazards = check_hazards(
    {"aqi": forecast["predictions"]["y_aqi"], "temp": forecast["predictions"]["y_temp"]}
)
alerts = draft_audience_alerts(hazards, forecast["predictions"])

# 3. Report: generate & save markdown briefing + 2x3 chart under reports/
report = generate_weather_report(
    forecast["predictions"], hazards, hourly=forecast.get("hourly")
)
save_weather_report(report, hourly=forecast.get("hourly"))

# 4. Drift: check live data/model drift and log events
data_drift = check_live_data_drift(window_hours=168)
model_drift = check_live_model_drift(ratio_threshold=1.35)
alert_team_on_drift([*data_drift["events"], *model_drift["events"]])
```

## Tool Status Matrix

| Package | Tools | Status | Backing Interface |
| --- | --- | --- | --- |
| `tools.common` | `sync_ledger_to_store`, `pull_ledger_from_store`, `append_forecasts`, `get_latest_forecasts`, `get_matured_forecasts`, `log_agent_call`, `get_failed_agent_calls`, `log_drift_event`, `save_alert_record`, `get_active_alerts`, `save_report_record`, `get_latest_reports`, `load_prompt`, `call_llm_with_fallback` | **Implemented** | `atmos.data` (`hopsworks` + `ledger`) + pluggable `llm_fn` |
| `tools.forecast` | `fetch_live_observation`, `sync_dataset_from_store`, `refresh_processed_features`, `get_persistence_baseline`, `load_champion_model`, `predict_24h_forecast`, `save_forecast_to_ledger` | **Implemented** | `atmos.data`, `atmos.preprocess`, `atmos.model` |
| `tools.alert` | `evaluate_forecast_hazards`, `check_hazards`, `load_alert_prompt`, `draft_audience_alerts` | **Implemented** | Deterministic rules + `call_llm_with_fallback` + ledger |
| `tools.report` | `load_report_prompt`, `build_fallback_report`, `generate_weather_report`, `plot_24h_forecast`, `save_weather_report` | **Implemented** | Deterministic fallback + `call_llm_with_fallback` + `reports/` + ledger |
| `tools.drift` | `run_split_drift_audit`, `trigger_extra_training` *(retrains `baseline`/`statistical`/`gbdt` + adaptive `hybrid` SLSQP weights; supports `ATMOS_RETRAIN_DEEP=0` and `drift_severity="high"` single-model vs hybrid selection)*, `check_live_data_drift`, `check_live_model_drift`, `alert_team_on_drift` | **Implemented** | `atmos.eda`, `atmos.model`, `atmos.data` ledger |

---

## Resources

- [LangGraph Documentation](https://langchain-ai.github.io/langgraph/)
- [Hopsworks Feature Store](https://www.hopsworks.ai/)
- [US EPA Air Quality Index (AQI) Technical Assistance](https://www.airnow.gov/aqi/aqi-basics/)
- [Open-Meteo API Documentation](https://open-meteo.com/en/docs)

## Data Source and License

Data is sourced from [Open-Meteo](https://open-meteo.com/), licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). Code in this repository is licensed under the [MIT License](../LICENSE).

## Author

Hafiz Muhammad Noor · [GitHub](https://github.com/cmd-HMN) · [Website](https://hafiz-muhammad-noor.site)
