from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from data.core.config import PROJECT_ROOT
from data.core.exceptions import DataValidationError

logger = logging.getLogger(__name__)

FORECASTS_FILE = "forecasts.jsonl"
AGENT_CALLS_FILE = "agent_calls.jsonl"
DRIFT_EVENTS_FILE = "drift_events.jsonl"
ALERTS_FILE = "alerts.jsonl"
REPORTS_FILE = "reports.jsonl"

_FORECAST_KEYS = (
    "issue_time_utc",
    "forecast_time_utc",
    "metric",
    "forecast",
    "model_key",
)
_AGENT_CALL_KEYS = (
    "time_utc",
    "agent_name",
    "provider",
    "prompt",
    "response",
    "latency_ms",
    "status",
)
_DRIFT_EVENT_KEYS = (
    "time_utc",
    "metric",
    "drift_type",
    "score",
    "threshold",
    "action_taken",
)


def _ledger_path(filename: str, base_dir: Path | None = None) -> Path:
    folder = base_dir or (PROJECT_ROOT / "dataset" / "ledger")
    return folder / filename


def _to_record_dict(item: Mapping[str, Any] | Any) -> dict[str, Any]:
    if isinstance(item, Mapping):
        return dict(item)
    if is_dataclass(item) and not isinstance(item, type):
        return asdict(item)
    raise DataValidationError(
        f"Expected mapping or dataclass record, got {type(item).__name__}"
    )


def _parse_utc(value: Any) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise DataValidationError(f"Invalid UTC timestamp: {value!r}")
    normalized = value.strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise DataValidationError(f"Invalid ISO-8601 timestamp: {value!r}") from exc
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _resolve_now(now_utc: str | None = None) -> datetime:
    return _parse_utc(now_utc) if now_utc is not None else datetime.now(UTC)


def _validate_required(
    row: dict[str, Any], required: tuple[str, ...], label: str
) -> None:
    missing = [key for key in required if key not in row or row[key] is None]
    if missing:
        raise DataValidationError(
            f"Missing required {label} field(s): {', '.join(missing)}"
        )


def _validate_number(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DataValidationError(
            f"Field '{field_name}' must be numeric, got {type(value).__name__}"
        )
    return float(value)


def _append_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> Path:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    except OSError as exc:
        raise DataValidationError(f"Failed to append ledger {path}: {exc}") from exc
    logger.info("Appended %d row(s) to %s", len(rows), path)
    return path


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line_no, raw_line in enumerate(handle, start=1):
                text = raw_line.strip()
                if not text:
                    continue
                parsed = json.loads(text)
                if not isinstance(parsed, dict):
                    raise DataValidationError(
                        f"Ledger {path} line {line_no} is not a JSON object"
                    )
                rows.append(parsed)
    except (OSError, json.JSONDecodeError) as exc:
        raise DataValidationError(f"Failed to read ledger {path}: {exc}") from exc
    return rows


def append_forecasts(
    records: Sequence[Mapping[str, Any] | Any],
    base_dir: Path | None = None,
) -> Path:
    if not records:
        raise DataValidationError("Cannot append empty forecast records")
    validated: list[dict[str, Any]] = []
    for item in records:
        row = _to_record_dict(item)
        _validate_required(row, _FORECAST_KEYS, "forecast")
        _parse_utc(row["issue_time_utc"])
        _parse_utc(row["forecast_time_utc"])
        row["forecast"] = _validate_number(row["forecast"], "forecast")
        validated.append(row)
    return _append_jsonl(_ledger_path(FORECASTS_FILE, base_dir), validated)


def get_latest_forecasts(
    limit: int = 24,
    base_dir: Path | None = None,
) -> list[dict[str, Any]]:
    if limit < 0:
        raise DataValidationError(f"limit must be >= 0, got {limit}")
    if limit == 0:
        return []
    rows = _read_jsonl(_ledger_path(FORECASTS_FILE, base_dir))
    return rows[-limit:]


def get_matured_forecasts(
    now_utc: str | None = None,
    base_dir: Path | None = None,
) -> list[dict[str, Any]]:
    cutoff = _resolve_now(now_utc)
    rows = _read_jsonl(_ledger_path(FORECASTS_FILE, base_dir))
    return [row for row in rows if _parse_utc(row["forecast_time_utc"]) <= cutoff]


def log_agent_call(
    record: Mapping[str, Any] | Any,
    base_dir: Path | None = None,
) -> Path:
    row = _to_record_dict(record)
    _validate_required(row, _AGENT_CALL_KEYS, "agent_call")
    _parse_utc(row["time_utc"])
    row["latency_ms"] = _validate_number(row["latency_ms"], "latency_ms")
    row.setdefault("error", "")
    return _append_jsonl(_ledger_path(AGENT_CALLS_FILE, base_dir), [row])


def get_failed_agent_calls(
    limit: int = 50,
    base_dir: Path | None = None,
) -> list[dict[str, Any]]:
    if limit < 0:
        raise DataValidationError(f"limit must be >= 0, got {limit}")
    if limit == 0:
        return []
    rows = _read_jsonl(_ledger_path(AGENT_CALLS_FILE, base_dir))
    failed = [row for row in rows if str(row.get("status", "")).lower() != "ok"]
    return failed[-limit:]


def log_drift_event(
    event: Mapping[str, Any] | Any,
    base_dir: Path | None = None,
) -> Path:
    row = _to_record_dict(event)
    _validate_required(row, _DRIFT_EVENT_KEYS, "drift_event")
    _parse_utc(row["time_utc"])
    row["score"] = _validate_number(row["score"], "score")
    row["threshold"] = _validate_number(row["threshold"], "threshold")
    return _append_jsonl(_ledger_path(DRIFT_EVENTS_FILE, base_dir), [row])


def save_alert_record(
    alert_payload: Mapping[str, Any] | Any,
    base_dir: Path | None = None,
) -> Path:
    row = _to_record_dict(alert_payload)
    if not row:
        raise DataValidationError("Cannot save empty alert payload")
    if not row.get("time_utc"):
        row["time_utc"] = datetime.now(UTC).isoformat()
    else:
        _parse_utc(row["time_utc"])
    return _append_jsonl(_ledger_path(ALERTS_FILE, base_dir), [row])


def get_active_alerts(
    hours: int = 24,
    now_utc: str | None = None,
    base_dir: Path | None = None,
) -> list[dict[str, Any]]:
    if hours < 0:
        raise DataValidationError(f"hours must be >= 0, got {hours}")
    cutoff = _resolve_now(now_utc)
    window_start = cutoff - timedelta(hours=hours)
    rows = _read_jsonl(_ledger_path(ALERTS_FILE, base_dir))
    return [
        row for row in rows if window_start <= _parse_utc(row["time_utc"]) <= cutoff
    ]


def save_report_record(
    report_payload: Mapping[str, Any] | Any,
    base_dir: Path | None = None,
) -> Path:
    row = _to_record_dict(report_payload)
    if not row:
        raise DataValidationError("Cannot save empty report payload")
    if not row.get("time_utc"):
        row["time_utc"] = datetime.now(UTC).isoformat()
    return _append_jsonl(_ledger_path(REPORTS_FILE, base_dir), [row])


def get_latest_reports(
    limit: int = 10,
    base_dir: Path | None = None,
) -> list[dict[str, Any]]:
    if limit < 0:
        raise DataValidationError(f"limit must be >= 0, got {limit}")
    if limit == 0:
        return []
    rows = _read_jsonl(_ledger_path(REPORTS_FILE, base_dir))
    return rows[-limit:]
