from __future__ import annotations

from collections.abc import Sequence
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


def append_forecasts(
    records: Sequence[ForecastRecord],
    base_dir: Path | None = None,
) -> Path:
    return Path(atmos_data.append_forecasts(records, base_dir=base_dir))


def get_latest_forecasts(
    limit: int = 24,
    base_dir: Path | None = None,
) -> list[dict[str, Any]]:
    return list(atmos_data.get_latest_forecasts(limit=limit, base_dir=base_dir))


def get_matured_forecasts(
    now_utc: str | None = None,
    base_dir: Path | None = None,
) -> list[dict[str, Any]]:
    return list(atmos_data.get_matured_forecasts(now_utc=now_utc, base_dir=base_dir))


def log_agent_call(
    record: AgentCallRecord,
    base_dir: Path | None = None,
) -> Path:
    return Path(atmos_data.log_agent_call(record, base_dir=base_dir))


def get_failed_agent_calls(
    limit: int = 50,
    base_dir: Path | None = None,
) -> list[dict[str, Any]]:
    return list(atmos_data.get_failed_agent_calls(limit=limit, base_dir=base_dir))


def log_drift_event(
    event: DriftEvent,
    base_dir: Path | None = None,
) -> Path:
    return Path(atmos_data.log_drift_event(event, base_dir=base_dir))


def save_alert_record(
    alert_payload: dict[str, Any],
    base_dir: Path | None = None,
) -> Path:
    return Path(atmos_data.save_alert_record(alert_payload, base_dir=base_dir))


def get_active_alerts(
    hours: int = 24,
    now_utc: str | None = None,
    base_dir: Path | None = None,
) -> list[dict[str, Any]]:
    return list(
        atmos_data.get_active_alerts(
            hours=hours,
            now_utc=now_utc,
            base_dir=base_dir,
        )
    )


def save_report_record(
    report_payload: Any,
    base_dir: Path | None = None,
) -> Path:
    return Path(atmos_data.save_report_record(report_payload, base_dir=base_dir))


def get_latest_reports(
    limit: int = 10,
    base_dir: Path | None = None,
) -> list[dict[str, Any]]:
    return list(atmos_data.get_latest_reports(limit=limit, base_dir=base_dir))
