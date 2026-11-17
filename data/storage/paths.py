import logging
from pathlib import Path

import pandas as pd

from data.core.config import PROJECT_ROOT
from data.core.exceptions import DataValidationError

logger = logging.getLogger(__name__)


def _format_name(name: str) -> str:
    chars = [c if c.isalnum() or c in ("-", "_") else "_" for c in name.strip().lower()]
    return "".join(chars) or "unknown"


def get_history_path(name: str, start: str, end: str, base_dir: Path | None = None) -> Path:
    folder = (base_dir or (PROJECT_ROOT / "dataset")) / "raw"
    folder.mkdir(parents=True, exist_ok=True)
    slug = _format_name(name)
    s_tag, e_tag = start[:7], end[:7]
    return folder / f"{slug}_hourly_{s_tag}_{e_tag}.csv"


def get_live_path(name: str, base_dir: Path | None = None) -> Path:
    folder = (base_dir or (PROJECT_ROOT / "dataset")) / "live"
    folder.mkdir(parents=True, exist_ok=True)
    slug = _format_name(name)
    return folder / f"{slug}_live.csv"


def get_today_path(name: str, base_dir: Path | None = None) -> Path:
    folder = (base_dir or (PROJECT_ROOT / "dataset")) / "raw"
    folder.mkdir(parents=True, exist_ok=True)
    slug = _format_name(name)
    return folder / f"{slug}_today.csv"


def save_csv(df: pd.DataFrame, path: Path) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=True if "time" not in df.columns else False)
        logger.info(f"Saved {len(df)} rows to {path}")
    except Exception as e:
        raise DataValidationError(f"Failed to save CSV {path}: {e}") from e


def append_live_csv(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            existing = pd.read_csv(path)
            combined = pd.concat([existing, df], ignore_index=True)
            combined = combined.drop_duplicates(subset=["time"], keep="last")
        else:
            combined = df
        combined.to_csv(path, index=False)
        logger.info(f"Updated live data: {len(combined)} rows at {path}")
        return combined
    except Exception as e:
        msg = f"Failed to append live CSV {path}: {e}"
        raise DataValidationError(msg) from e


def append_today_csv(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        reset_df = df.reset_index() if "time" not in df.columns else df.copy()
        if path.exists():
            existing = pd.read_csv(path)
            combined = pd.concat([existing, reset_df], ignore_index=True)
            combined = combined.drop_duplicates(subset=["time"], keep="last")
        else:
            combined = reset_df
        combined.to_csv(path, index=False)
        logger.info(f"Updated today data: {len(combined)} rows at {path}")
        return combined
    except Exception as e:
        msg = f"Failed to update today CSV {path}: {e}"
        raise DataValidationError(msg) from e
