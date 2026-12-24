from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from data.core.config import PROJECT_ROOT
from data.core.exceptions import DataValidationError

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)


def _format_name(name: str) -> str:
    chars = [c if c.isalnum() or c in ("-", "_") else "_" for c in name.strip().lower()]
    return "".join(chars) or "unknown"


def purge_stale_location_files(directory: Path, location: str) -> list[Path]:
    """Remove CSV files in a raw/live directory that belong to another location."""
    if not directory.is_dir():
        return []
    prefix = f"{_format_name(location)}_"
    removed: list[Path] = []
    for path in sorted(directory.glob("*.csv")):
        if not path.name.startswith(prefix):
            path.unlink(missing_ok=True)
            removed.append(path)
            logger.info(f"Removed stale location file: {path}")
    return removed


def get_history_path(
    name: str, start: str, end: str, base_dir: Path | None = None
) -> Path:
    folder = (base_dir or (PROJECT_ROOT / "dataset")) / "raw"
    folder.mkdir(parents=True, exist_ok=True)
    slug = _format_name(name)
    same_m = len(start) == 10 and len(end) == 10 and start[:7] == end[:7]
    s_tag = start[:10] if same_m else start[:7]
    e_tag = end[:10] if same_m else end[:7]
    return folder / f"{slug}_hourly_{s_tag}_{e_tag}.csv"


def get_live_path(
    name: str,
    date_str: str | None = None,
    base_dir: Path | None = None,
) -> Path:
    folder = (base_dir or (PROJECT_ROOT / "dataset")) / "live"
    folder.mkdir(parents=True, exist_ok=True)
    slug = _format_name(name)
    day = date_str or datetime.now(UTC).strftime("%Y-%m-%d")
    return folder / f"{slug}_hourly_live_{day}.csv"


def save_csv(df: pd.DataFrame, path: Path) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index="time" not in df.columns)
        logger.info(f"Saved {len(df)} rows to {path}")
    except Exception as e:
        raise DataValidationError(f"Failed to save CSV {path}: {e}") from e


def append_live_csv(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    import pandas as pd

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
