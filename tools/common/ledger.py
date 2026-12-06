from __future__ import annotations

from pathlib import Path
from typing import Any

from atmos import data as atmos_data
from tools.common.schemas import AgentCallRecord, DriftEvent, ForecastRecord


def sync_ledger_to_store(
    subdir: str = "ledger",
    local_dir: Path | None = None,
    use_rich: bool = False,
) -> list[str]:
    return list(
        atmos_data.push_dataset(
            subdirs=[subdir],
            local_dir=local_dir,
            use_rich=use_rich,
        )
    )


def pull_ledger_from_store(
    subdir: str = "ledger",
    local_dir: Path | None = None,
    use_rich: bool = False,
) -> list[Path]:
    return list(
        atmos_data.pull_dataset(
            subdirs=[subdir],
            local_dir=local_dir,
            use_rich=use_rich,
        )
    )


def append_forecasts(records: list[ForecastRecord]) -> Path:
    # TODO: Implement via `atmos.data` once `data/storage/ledger.py` Forecast Ledger is added.
    raise NotImplementedError(
        f"append_forecasts pending data/storage/ledger.py ({len(records)} records)"
    )


def get_latest_forecasts(limit: int = 24) -> list[dict[str, Any]]:
    # TODO: Implement via `atmos.data` once `data/storage/ledger.py` Forecast Ledger is added.
    raise NotImplementedError(
        f"get_latest_forecasts pending data/storage/ledger.py (limit={limit})"
    )


def get_matured_forecasts(now_utc: str | None = None) -> list[dict[str, Any]]:
    # TODO: Implement via `atmos.data` to join matured forecasts against observed actuals for Model Drift.
    raise NotImplementedError(
        f"get_matured_forecasts pending data/storage/ledger.py (now_utc={now_utc})"
    )


def log_agent_call(record: AgentCallRecord) -> Path:
    # TODO: Implement via `atmos.data` once `data/storage/ledger.py` Agent Call Log is added.
    raise NotImplementedError(
        f"log_agent_call pending data/storage/ledger.py (agent={record.agent_name})"
    )


def get_failed_agent_calls(limit: int = 50) -> list[dict[str, Any]]:
    # TODO: Implement via `atmos.data` to query failed LLM calls (failure log).
    raise NotImplementedError(
        f"get_failed_agent_calls pending data/storage/ledger.py (limit={limit})"
    )


def log_drift_event(event: DriftEvent) -> Path:
    # TODO: Implement via `atmos.data` once `data/storage/ledger.py` Drift Log is added.
    raise NotImplementedError(
        f"log_drift_event pending data/storage/ledger.py (metric={event.metric})"
    )


def save_alert_record(alert_payload: dict[str, Any]) -> Path:
    # TODO: Implement via `atmos.data` once `data/storage/ledger.py` alert persistence is added.
    raise NotImplementedError(
        f"save_alert_record pending data/storage/ledger.py (keys={list(alert_payload)})"
    )


def get_active_alerts(hours: int = 24) -> list[dict[str, Any]]:
    # TODO: Implement via `atmos.data` once `data/storage/ledger.py` alert query is added.
    raise NotImplementedError(
        f"get_active_alerts pending data/storage/ledger.py (hours={hours})"
    )
