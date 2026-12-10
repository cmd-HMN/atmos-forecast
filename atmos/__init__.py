from __future__ import annotations

import importlib
from typing import Any

from atmos.api import agents, data, eda, model, preprocess

_TOP_LEVEL_EXPORTS: dict[str, tuple[str, str]] = {
    "load_yaml_config": ("common.config", "load_yaml_config"),
    "ETATracker": ("common.eta", "ETATracker"),
    "setup_logging": ("common.logging", "setup_logging"),
    "history": ("data.fetchers.history", "history"),
    "live": ("data.fetchers.live", "live"),
    "pull_dataset": ("data.storage.hopsworks", "pull_dataset"),
    "push_dataset": ("data.storage.hopsworks", "push_dataset"),
    "run_eda": ("eda.runner", "run_eda"),
    "run_preprocessing": ("preprocessing.runner", "run_preprocessing"),
    "run_models": ("model.runner", "run_models"),
    "BaseModel": ("model.core.base", "BaseModel"),
    "ModelRegistry": ("model.registry", "ModelRegistry"),
    "ChampionSelector": ("model.registry", "ChampionSelector"),
}


def __getattr__(name: str) -> Any:
    if name in _TOP_LEVEL_EXPORTS:
        mod_path, attr = _TOP_LEVEL_EXPORTS[name]
        mod = importlib.import_module(mod_path)
        return getattr(mod, attr)
    raise AttributeError(f"module 'atmos' has no attribute '{name}'")


def __dir__() -> list[str]:
    return sorted([*__all__, *_TOP_LEVEL_EXPORTS.keys()])


__version__ = "0.1.0"

__all__ = [
    "__version__",
    "agents",
    "data",
    "eda",
    "model",
    "preprocess",
]
