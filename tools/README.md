# AgentWeather Tools Layer (`tools/`)

Isolated tool layer for the four LangGraph agents (**Forecast**, **Alert**, **Weather Report**, **Drift**).

## Isolation Rule
Every tool module in `tools/` imports **strictly from `atmos`** (`from atmos import data, eda, preprocess, model, load_yaml_config`) — never directly from `data.*`, `eda.*`, `preprocessing.*`, or `model.*`.

## Tool Status Matrix

| Package | Tool / Function | Status | Backing Interface |
| --- | --- | --- | --- |
| `tools.common` | `sync_ledger_to_store`, `pull_ledger_from_store`, `load_prompt` | **Implemented** | `atmos.data.push_dataset` / `pull_dataset` |
| `tools.common` | `append_forecasts`, `get_latest_forecasts`, `get_matured_forecasts`, `log_agent_call`, `get_failed_agent_calls`, `log_drift_event`, `save_alert_record`, `get_active_alerts` | `TODO` | Pending `data/storage/ledger.py` |
| `tools.common` | `call_llm_with_fallback` | `TODO` | Pending Groq client + fallback + call log |
| `tools.forecast` | `fetch_live_observation`, `sync_dataset_from_store`, `refresh_processed_features`, `get_persistence_baseline` | **Implemented** | `atmos.data`, `atmos.preprocess`, `atmos.model` |
| `tools.forecast` | `load_champion_model`, `predict_24h_forecast`, `save_forecast_to_ledger` | `TODO` | Pending `model/registry/inference.py` + Ledger |
| `tools.alert` | `evaluate_forecast_hazards`, `check_hazards`, `load_alert_prompt` | **Implemented** | Deterministic rules + `atmos.load_yaml_config` |
| `tools.alert` | `draft_audience_alerts` | `TODO` | Pending `call_llm_with_fallback` + Ledger |
| `tools.report` | `load_report_prompt`, `build_fallback_report` | **Implemented** | Deterministic markdown fallback + `prompts.md` |
| `tools.report` | `generate_weather_report`, `save_weather_report` | `TODO` | Pending `call_llm_with_fallback` + `reports/` sink |
| `tools.drift` | `run_split_drift_audit`, `trigger_extra_training` | **Implemented** | `atmos.eda.split_drift_summary`, `atmos.model.run_models` |
| `tools.drift` | `check_live_data_drift`, `check_live_model_drift`, `alert_team_on_drift` | `TODO` | Pending live drift API + Drift Log + notifier |
