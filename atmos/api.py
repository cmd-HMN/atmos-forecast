from __future__ import annotations

import importlib
from types import ModuleType
from typing import Any


class _LazyModuleFacade:
    def __init__(self, name: str, exports: dict[str, tuple[str, str]]) -> None:
        self._name = name
        self._exports = exports

    def __getattr__(self, item: str) -> Any:
        if item in self._exports:
            mod_path, attr = self._exports[item]
            mod = importlib.import_module(mod_path)
            return getattr(mod, attr)
        raise AttributeError(f"atmos.{self._name} has no attribute '{item}'")

    def __dir__(self) -> list[str]:
        return sorted(self._exports.keys())

    def __repr__(self) -> str:
        return f"<atmos.{self._name} API ({', '.join(sorted(self._exports))})>"


data = _LazyModuleFacade(
    "data",
    {
        "history": ("data.fetchers.history", "history"),
        "live": ("data.fetchers.live", "live"),
        "fetch_history": ("data.fetchers.history", "fetch_history"),
        "fetch_live": ("data.fetchers.live", "fetch_live"),
        "pull_dataset": ("data.storage.hopsworks", "pull_dataset"),
        "push_dataset": ("data.storage.hopsworks", "push_dataset"),
        "load_config": ("data.core.config", "load_config"),
        "append_forecasts": ("data.storage.ledger", "append_forecasts"),
        "get_latest_forecasts": ("data.storage.ledger", "get_latest_forecasts"),
        "get_matured_forecasts": ("data.storage.ledger", "get_matured_forecasts"),
        "log_agent_call": ("data.storage.ledger", "log_agent_call"),
        "get_failed_agent_calls": ("data.storage.ledger", "get_failed_agent_calls"),
        "log_drift_event": ("data.storage.ledger", "log_drift_event"),
        "save_alert_record": ("data.storage.ledger", "save_alert_record"),
        "get_active_alerts": ("data.storage.ledger", "get_active_alerts"),
        "save_report_record": ("data.storage.ledger", "save_report_record"),
        "get_latest_reports": ("data.storage.ledger", "get_latest_reports"),
    },
)

eda = _LazyModuleFacade(
    "eda",
    {
        "run_eda": ("eda.runner", "run_eda"),
        "EDARunner": ("eda.runner", "EDARunner"),
        "load_raw_dataset": ("eda.core.loader", "load_raw_dataset"),
        "audit_physical_bounds": ("eda.analysis.quality", "audit_physical_bounds"),
        "spike_summary": ("eda.analysis.quality", "spike_summary"),
        "log1p_skew_comparison": (
            "eda.analysis.distributions",
            "log1p_skew_comparison",
        ),
        "mstl_variance_report": ("eda.analysis.temporal", "mstl_variance_report"),
        "compute_acf_pacf": ("eda.analysis.temporal", "compute_acf_pacf"),
        "stationarity_report": ("eda.analysis.temporal", "stationarity_report"),
        "near_duplicate_pairs": ("eda.analysis.relationships", "near_duplicate_pairs"),
        "split_drift_summary": ("eda.analysis.relationships", "split_drift_summary"),
        "check_data_drift": ("eda.analysis.relationships", "check_data_drift"),
        "check_model_drift": ("eda.analysis.relationships", "check_model_drift"),
    },
)

preprocess = _LazyModuleFacade(
    "preprocess",
    {
        "run_preprocessing": ("preprocessing.runner", "run_preprocessing"),
        "PreprocessRunner": ("preprocessing.runner", "PreprocessRunner"),
        "run_p1": ("preprocessing.stages.ingest", "run_p1"),
        "run_p2": ("preprocessing.stages.features_base", "run_p2"),
        "run_p3": ("preprocessing.stages.features_lag", "run_p3"),
        "run_p4": ("preprocessing.stages.splits", "run_p4"),
        "build_base_features": (
            "preprocessing.stages.features_base",
            "build_base_features",
        ),
        "build_features": ("preprocessing.stages.features_lag", "build_features"),
    },
)

model = _LazyModuleFacade(
    "model",
    {
        "run_models": ("model.runner", "run_models"),
        "ModelRunner": ("model.runner", "ModelRunner"),
        "BaseModel": ("model.core.base", "BaseModel"),
        "ModelRegistry": ("model.registry", "ModelRegistry"),
        "ChampionSelector": ("model.registry", "ChampionSelector"),
        "load_splits": ("model.core.data", "load_splits"),
        "load_persistence_baseline": (
            "model.core.data",
            "load_persistence_baseline",
        ),
        "compare_against_baseline": (
            "model.core.metrics",
            "compare_against_baseline",
        ),
        "load_champion": ("model.registry.inference", "load_champion"),
        "predict_latest": ("model.registry.inference", "predict_latest"),
        "run_explain": ("model.explain", "run_explain"),
    },
)


agents = _LazyModuleFacade(
    "agents",
    {
        "build_agent_graph": ("agents.graph", "build_agent_graph"),
        "run_agents": ("agents.graph", "run_agents"),
        "make_groq_llm_fn": ("agents.llm", "make_groq_llm_fn"),
    },
)


def load_common() -> ModuleType:
    return importlib.import_module("common")


__all__ = [
    "agents",
    "data",
    "eda",
    "load_common",
    "model",
    "preprocess",
]
