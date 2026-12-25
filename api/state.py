from __future__ import annotations

import asyncio
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from api.github_sync import fetch_github_report_text
from atmos import data as atmos_data
from atmos import load_yaml_config
from atmos import model as atmos_model
from common.config import PROJECT_ROOT
from common.exceptions import DataMissingError, PipelineError
from data.core.exceptions import DataFetchError, DataValidationError
from model.registry.inference import deep_available, gbdt_available
from tools.common import (
    get_active_alerts,
    get_failed_agent_calls,
    get_latest_forecasts,
    get_latest_reports,
    pull_ledger_from_store,
)
from tools.forecast import load_cached_prediction, write_family_prediction

logger = logging.getLogger(__name__)


MODEL_FAMILIES = ("baseline", "statistical", "deep", "gbdt", "hybrid")


def _read_json_safe(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _read_jsonl_tail(path: Path, limit: int = 50) -> list[dict[str, Any]]:
    if not path.is_file() or limit <= 0:
        return []
    rows: list[dict[str, Any]] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            text = line.strip()
            if not text:
                continue
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                rows.append(parsed)
    except (OSError, json.JSONDecodeError):
        return []
    return rows[-limit:]


class ApiState:
    def __init__(self, root: Path | None = None) -> None:
        self.root: Path = root or PROJECT_ROOT
        self.lock: asyncio.Lock = asyncio.Lock()
        self.running_job: str | None = None
        self.last_run_utc: str | None = None
        self.last_job: str | None = None
        self.last_status: str = "idle"
        self.last_error: str | None = None

    @property
    def ledger_dir(self) -> Path:
        return self.root / "dataset" / "ledger"

    @property
    def predictions_dir(self) -> Path:
        return self.root / "dataset" / "predictions"

    @property
    def reports_dir(self) -> Path:
        return self.root / "reports"

    @property
    def models_dir(self) -> Path:
        return self.root / "models"

    @property
    def assets_dir(self) -> Path:
        return self.root / "assets"

    def bootstrap_from_store(self) -> dict[str, Any]:
        pulled_ledger = 0
        pulled_predictions = 0
        pulled_models = 0
        try:
            pulled_ledger = len(
                pull_ledger_from_store(
                    local_dir=self.root / "dataset",
                    use_rich=False,
                )
            )
        except (
            RuntimeError,
            ValueError,
            OSError,
            PipelineError,
            DataValidationError,
            DataFetchError,
        ) as exc:
            logger.warning("Bootstrap ledger pull skipped (using local cache): %s", exc)

        try:
            pulled_predictions = len(
                atmos_data.pull_dataset(
                    subdirs=["predictions"],
                    local_dir=self.root / "dataset",
                    use_rich=False,
                )
            )
        except (
            RuntimeError,
            ValueError,
            OSError,
            PipelineError,
            DataValidationError,
            DataFetchError,
        ) as exc:
            logger.warning(
                "Bootstrap predictions pull skipped (using local cache): %s", exc
            )

        try:
            cfg = load_yaml_config()
            remote_root = str(
                cfg.get("models", {}).get("remote_root", "Resources/models")
            )
            for subdir in ("baseline", "statistical", "deep", "gbdt", "hybrid", "explain"):
                try:
                    pulled_models += len(
                        atmos_data.pull_dataset(
                            subdirs=[subdir],
                            local_dir=self.models_dir,
                            remote_root=remote_root,
                            use_rich=False,
                        )
                    )
                except (
                    RuntimeError,
                    ValueError,
                    OSError,
                    PipelineError,
                    DataValidationError,
                    DataFetchError,
                ) as sub_exc:
                    logger.warning(
                        "Bootstrap pull skipped for models/%s: %s", subdir, sub_exc
                    )
        except (
            RuntimeError,
            ValueError,
            OSError,
            PipelineError,
            DataValidationError,
            DataFetchError,
        ) as exc:
            logger.warning("Bootstrap model pull skipped (using local cache): %s", exc)

        return {
            "pulled_ledger_files": pulled_ledger,
            "pulled_prediction_files": pulled_predictions,
            "pulled_model_files": pulled_models,
        }

    def champion_info(self, family: str = "auto") -> dict[str, Any] | None:
        if family != "auto":
            return _read_json_safe(self.models_dir / family / "champion.json")
        best: dict[str, Any] | None = None
        best_gain = float("-inf")
        for fam in MODEL_FAMILIES:
            if fam == "deep" and not deep_available():
                continue
            if fam == "gbdt" and not gbdt_available():
                continue
            info = _read_json_safe(self.models_dir / fam / "champion.json")
            if info is None:
                continue
            gain = float(
                info.get(
                    "val_rmse_gain_pct",
                    info.get("mean_rmse_gain_pct", float("-inf")),
                )
            )
            if gain > best_gain:
                best_gain = gain
                best = info
        return best

    def models_payload(self) -> dict[str, Any]:
        families: dict[str, Any] = {}
        for fam in MODEL_FAMILIES:
            fam_dir = self.models_dir / fam
            champ = _read_json_safe(fam_dir / "champion.json")
            lb = _read_json_safe(fam_dir / "leaderboard.json")
            if champ is not None or lb is not None:
                families[fam] = {
                    "champion": champ,
                    "leaderboard": lb,
                }
        best = self.champion_info("auto") or {}
        return {
            "active_family": best.get("family", "baseline"),
            "active_champion": best.get("registry_key"),
            "available_families": sorted(families.keys()),
            "families": families,
        }

    def health_payload(self) -> dict[str, Any]:
        champ = self.champion_info("auto") or {}
        family_champions = {
            fam: info.get("registry_key")
            for fam in MODEL_FAMILIES
            if (info := self.champion_info(fam)) is not None
        }
        return {
            "status": "ok",
            "time_utc": datetime.now(UTC).isoformat(),
            "champion": champ.get("registry_key"),
            "champion_gain_pct": champ.get("mean_rmse_gain_pct"),
            "families": family_champions,
            "job": {
                "running": self.running_job is not None,
                "current_job": self.running_job,
                "last_job": self.last_job,
                "last_run_utc": self.last_run_utc,
                "last_status": self.last_status,
                "last_error": self.last_error,
            },
        }

    def forecast_payload(
        self,
        limit: int = 216,
        family: str | None = None,
        hours: int = 24,
    ) -> dict[str, Any]:
        active_champ = self.champion_info("auto") or self.champion_info("baseline")
        active_family = str((active_champ or {}).get("family", "baseline"))
        requested = family or "auto"
        target_family = active_family if requested == "auto" else requested

        cached = load_cached_prediction(
            target_family,
            predictions_dir=self.predictions_dir,
            root=self.root,
        )
        if cached is not None and cached.get("hourly"):
            hourly = list(cached["hourly"])[-hours:]
            resolved_family = str(cached.get("family") or target_family)
            return {
                "family": resolved_family,
                "champion": self.champion_info(resolved_family),
                "count": len(hourly),
                "latest": hourly[-1] if hourly else None,
                "hourly": hourly,
            }

        if family is not None and family != "baseline":
            try:
                res = atmos_model.predict_latest(family=family, root=self.root)
                resolved_family = str(res.get("family") or target_family)
                try:
                    write_family_prediction(
                        family=resolved_family,
                        result=res,
                        predictions_dir=self.predictions_dir,
                        root=self.root,
                    )
                except OSError as exc:
                    logger.warning("Could not write prediction cache: %s", exc)
                hourly = [
                    {
                        "issue_time_utc": item.get("issue_time_utc"),
                        "forecast_time_utc": item.get("forecast_time_utc"),
                        "model_key": res.get("registry_key"),
                        "predictions": dict(item.get("predictions", {})),
                    }
                    for item in list(res.get("hourly", []))[-hours:]
                ]
                return {
                    "family": resolved_family,
                    "champion": self.champion_info(resolved_family),
                    "count": len(hourly),
                    "latest": hourly[-1] if hourly else None,
                    "hourly": hourly,
                }
            except DataMissingError:
                if requested not in ("auto", "baseline"):
                    raise

        rows = get_latest_forecasts(limit=limit, base_dir=self.ledger_dir)
        by_time: dict[str, dict[str, Any]] = {}
        for row in rows:
            fc_time = str(row.get("forecast_time_utc", ""))
            if not fc_time:
                continue
            bucket = by_time.setdefault(
                fc_time,
                {
                    "issue_time_utc": row.get("issue_time_utc"),
                    "forecast_time_utc": fc_time,
                    "model_key": row.get("model_key"),
                    "predictions": {},
                },
            )
            bucket["issue_time_utc"] = row.get("issue_time_utc")
            bucket["model_key"] = row.get("model_key")
            bucket["predictions"][str(row["metric"])] = float(row["forecast"])
        hourly = [by_time[k] for k in sorted(by_time.keys())[-hours:]]
        latest = hourly[-1] if hourly else None
        active_champ = self.champion_info("auto") or self.champion_info("baseline")
        active_family = str((active_champ or {}).get("family", "baseline"))
        return {
            "family": active_family,
            "champion": active_champ,
            "count": len(hourly),
            "latest": latest,
            "hourly": hourly,
        }

    def report_payload(self) -> dict[str, Any]:
        reports = get_latest_reports(limit=5, base_dir=self.ledger_dir)
        readme_path = self.reports_dir / "README.md"
        chart_path = self.reports_dir / "latest_forecast.png"
        markdown = (
            readme_path.read_text(encoding="utf-8")
            if readme_path.is_file()
            else (reports[-1].get("markdown_body", "") if reports else "")
        )
        fallback_used = False
        if not markdown.strip():
            github_markdown = fetch_github_report_text()
            if github_markdown:
                markdown = github_markdown
                fallback_used = True
        latest_report = reports[-1] if reports else None
        if latest_report is None and markdown.strip():
            latest_report = {
                "time_utc": None,
                "trigger": "github-reports",
                "headline": "Lahore 24h Outlook",
                "markdown_body": markdown,
                "alert_count": 0,
                "metrics_included": [],
            }
        has_chart = chart_path.is_file() or fallback_used
        return {
            "latest": latest_report,
            "markdown": markdown,
            "has_chart": has_chart,
            "chart_url": "/api/report/chart" if has_chart else None,
            "history_count": len(reports),
        }

    def alerts_payload(self, hours: int = 24) -> dict[str, Any]:
        active = get_active_alerts(hours=hours, base_dir=self.ledger_dir)
        return {
            "hours": hours,
            "count": len(active),
            "alerts": active,
        }

    def drift_payload(self, limit: int = 50) -> dict[str, Any]:
        drift_events = _read_jsonl_tail(
            self.ledger_dir / "drift_events.jsonl", limit=limit
        )
        failed_calls = [
            call
            for call in get_failed_agent_calls(limit=limit, base_dir=self.ledger_dir)
            if call.get("status") != "fallback"
            and not str(call.get("provider", "")).endswith(":fallback")
        ]
        return {
            "drift_count": len(drift_events),
            "drift_events": drift_events,
            "failed_agent_call_count": len(failed_calls),
            "failed_agent_calls": failed_calls,
        }

    def insights_payload(self) -> dict[str, Any]:
        explain_dir = self.models_dir / "explain"
        shap_files = (
            sorted(explain_dir.glob("shap_*.json")) if explain_dir.is_dir() else []
        )
        lime_files = (
            sorted(explain_dir.glob("lime_*.json")) if explain_dir.is_dir() else []
        )
        eda_charts = (
            sorted(
                f"/assets/eda/{p.name}" for p in (self.assets_dir / "eda").glob("*.png")
            )
            if (self.assets_dir / "eda").is_dir()
            else []
        )
        model_charts = (
            sorted(
                f"/assets/model/{p.name}"
                for p in (self.assets_dir / "model").glob("*.png")
            )
            if (self.assets_dir / "model").is_dir()
            else []
        )
        return {
            "shap": _read_json_safe(shap_files[-1]) if shap_files else None,
            "lime": _read_json_safe(lime_files[-1]) if lime_files else None,
            "eda_charts": eda_charts,
            "model_charts": model_charts,
        }
