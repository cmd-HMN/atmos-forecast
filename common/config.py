from pathlib import Path
from typing import Any

import yaml

from common.exceptions import ConfigError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = PROJECT_ROOT / "log"
ASSETS_DIR = PROJECT_ROOT / "assets"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"
SAMPLE_CONFIG_PATH = PROJECT_ROOT / "sample.config.yaml"


def load_yaml_config(path: Path | None = None) -> dict[str, Any]:
    cfg_path = path if path is not None else DEFAULT_CONFIG_PATH
    if not cfg_path.is_file() and path is None and SAMPLE_CONFIG_PATH.is_file():
        cfg_path = SAMPLE_CONFIG_PATH
    if not cfg_path.is_file():
        raise ConfigError(f"Configuration file not found: {cfg_path}")
    try:
        with cfg_path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {cfg_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"Expected mapping in configuration file: {cfg_path}")
    return data
