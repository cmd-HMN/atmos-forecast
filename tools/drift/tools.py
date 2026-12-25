from __future__ import annotations

import importlib.util
import logging
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from atmos import eda as atmos_eda
from atmos import load_yaml_config
from atmos import model as atmos_model
from tools.common.ledger import (
    get_matured_forecasts,
    log_drift_event,
    sync_ledger_to_store,
)
from tools.common.schemas import DriftEvent

logger = logging.getLogger(__name__)

DEFAULT_DRIFT_COLS: list[str] = [
    "aqi",
    "pm25",
    "temp",
    "humidity",
    "wind_speed",
    "uv_index",
    "rain_mm",
]


def run_split_drift_audit(
    cols: list[str] | None = None,
    config_path: Path | None = None,
) -> list[dict[str, Any]]:
    cfg = load_yaml_config(config_path)
    df = atmos_eda.load_raw_dataset(cfg=cfg)
    target_cols = cols or DEFAULT_DRIFT_COLS
    return list(atmos_eda.split_drift_summary(df, target_cols))


RETRAIN_FAMILIES: tuple[str, ...] = ("baseline", "statistical", "gbdt")
DEEP_RETRAIN_KEYS: list[str] = ["deep_ensemble_v6_seq"]
HYBRID_RETRAIN_KEYS: list[str] = ["hybrid_k4_v1_hybrid"]
HYBRID_HIGH_DRIFT_KEYS: list[str] = ["hybrid_k4_v1_hybrid", "hybrid_cpu5_v1_hybrid"]


def deep_available() -> bool:
    return importlib.util.find_spec("torch") is not None


def gbdt_available() -> bool:
    return (
        importlib.util.find_spec("lightgbm") is not None
        or importlib.util.find_spec("xgboost") is not None
    )


def _deep_retrain_enabled() -> bool:
    flag = os.getenv("ATMOS_RETRAIN_DEEP", "").strip().lower()
    if flag in ("0", "false", "no", "off"):
        return False
    return deep_available()


def _hybrid_retrain_enabled() -> bool:
    flag = os.getenv("ATMOS_RETRAIN_HYBRID", "").strip().lower()
    return flag not in ("0", "false", "no", "off")


def trigger_extra_training(
    family: str = "all",
    model_keys: list[str] | None = None,
    config_path: Path | None = None,
    push: bool = True,
    use_rich: bool = False,
    device: str | None = None,
    drift_severity: str | None = None,
) -> dict[str, Any]:
    if family != "all" or model_keys is not None:
        return dict(
            atmos_model.run_models(
                family=None if family == "all" else family,
                model_keys=model_keys,
                config_path=config_path,
                push=push,
                skip_plots=True,
                write_readme=False,
                use_rich=use_rich,
                device=device,
            )
        )

    families: dict[str, Any] = {}
    best_champ: dict[str, Any] | None = None
    best_gain = float("-inf")
    best_family: str | None = None

    def _record(fam_name: str, res: dict[str, Any]) -> None:
        nonlocal best_champ, best_gain, best_family
        families[fam_name] = res
        champ = res.get("champion") or {}
        gain = float(
            champ.get(
                "val_rmse_gain_pct",
                champ.get("mean_rmse_gain_pct", float("-inf")),
            )
        )
        if gain > best_gain:
            best_gain = gain
            best_champ = champ
            best_family = fam_name

    for fam in RETRAIN_FAMILIES:
        if fam == "gbdt" and not gbdt_available():
            continue
        res = dict(
            atmos_model.run_models(
                family=fam,
                model_keys=model_keys,
                config_path=config_path,
                push=push,
                skip_plots=True,
                write_readme=False,
                use_rich=use_rich,
                device=device,
            )
        )
        _record(fam, res)

    if _deep_retrain_enabled():
        deep_res = dict(
            atmos_model.run_models(
                family="deep",
                model_keys=DEEP_RETRAIN_KEYS,
                config_path=config_path,
                push=push,
                skip_plots=True,
                write_readme=False,
                use_rich=use_rich,
                device=device,
            )
        )
        _record("deep", deep_res)

    if _hybrid_retrain_enabled():
        if not deep_available():
            h_keys = ["hybrid_cpu5_v1_hybrid"]
        elif str(drift_severity or "").lower() == "high":
            h_keys = list(HYBRID_HIGH_DRIFT_KEYS)
        else:
            h_keys = list(HYBRID_RETRAIN_KEYS)
        try:
            hybrid_res = dict(
                atmos_model.run_models(
                    family="hybrid",
                    model_keys=h_keys,
                    config_path=config_path,
                    push=push,
                    skip_plots=True,
                    write_readme=False,
                    use_rich=use_rich,
                    device=device,
                )
            )
            _record("hybrid", hybrid_res)
        except (RuntimeError, ValueError, FileNotFoundError, OSError) as exc:
            logger.warning("Hybrid SLSQP re-fit skipped during drift retrain: %s", exc)

    selected_strategy = "hybrid" if best_family == "hybrid" else "single_model"
    return {
        "family": "all",
        "champion": best_champ,
        "selected_family": best_family,
        "selected_strategy": selected_strategy,
        "families": families,
    }


def _extract_baseline_rmse(champion: dict[str, Any]) -> dict[str, float]:
    metrics = champion.get("bundle", {}).get("metrics", {})
    split_metrics = metrics.get("val") or metrics.get("test") or {}
    out: dict[str, float] = {}
    for target, scores in split_metrics.items():
        if isinstance(scores, dict) and "rmse" in scores:
            out[str(target)] = float(scores["rmse"])
    if out:
        return out
    per_target = champion.get("champion_meta", {}).get("per_target_best", {})
    for target, info in per_target.items():
        if isinstance(info, dict) and "test_rmse" in info:
            out[str(target)] = float(info["test_rmse"])
    return out


def _filter_same_season_reference(reference_df: Any, current_df: Any) -> Any:
    if "time" not in reference_df.columns or "time" not in current_df.columns:
        return reference_df
    try:
        cur_months = current_df["time"].dt.month().drop_nulls().unique().to_list()
        if not cur_months:
            return reference_df
        seasonal = reference_df.filter(
            reference_df["time"].dt.month().is_in(cur_months)
        )
        if seasonal.height >= 100:
            return seasonal
    except (AttributeError, TypeError, ValueError):
        return reference_df
    return reference_df


def check_live_data_drift(
    window_hours: int = 168,
    psi_threshold: float = 0.2,
    cols: list[str] | None = None,
    config_path: Path | dict[str, Any] | None = None,
    reference_df: Any = None,
    current_df: Any = None,
    ledger_dir: Path | None = None,
    log_events: bool = True,
) -> dict[str, Any]:
    target_cols = cols or DEFAULT_DRIFT_COLS
    if reference_df is None or current_df is None:
        cfg = (
            config_path
            if isinstance(config_path, dict)
            else load_yaml_config(config_path)
        )
        raw_df = atmos_eda.load_raw_dataset(cfg=cfg).sort("time")
        if current_df is None:
            current_df = raw_df.tail(window_hours)
        if reference_df is None:
            full_ref = raw_df.head(max(raw_df.height - window_hours, 1))
            reference_df = _filter_same_season_reference(full_ref, current_df)

    report = dict(
        atmos_eda.check_data_drift(
            reference_df,
            current_df,
            cols=target_cols,
            psi_threshold=psi_threshold,
        )
    )
    events: list[DriftEvent] = []
    now_iso = datetime.now(UTC).isoformat()
    for row in report["rows"]:
        if row["status"] == "DRIFT":
            event = DriftEvent(
                time_utc=now_iso,
                metric=str(row["column"]),
                drift_type="data_drift",
                score=float(row["psi"]),
                threshold=float(psi_threshold),
                action_taken="alert_team",
            )
            events.append(event)
            if log_events:
                log_drift_event(event, base_dir=ledger_dir)
    return {**report, "events": events}


def check_live_model_drift(
    ratio_threshold: float = 1.35,
    config_path: Path | dict[str, Any] | None = None,
    now_utc: str | None = None,
    actuals_df: Any = None,
    baseline_rmse: dict[str, float] | None = None,
    ledger_dir: Path | None = None,
    root: Path | None = None,
    log_events: bool = True,
) -> dict[str, Any]:
    cfg = (
        config_path if isinstance(config_path, dict) else load_yaml_config(config_path)
    )
    matured = get_matured_forecasts(now_utc=now_utc, base_dir=ledger_dir)
    if actuals_df is None:
        actuals_df = atmos_eda.load_raw_dataset(cfg=cfg)
    if baseline_rmse is None:
        champion = atmos_model.load_champion(cfg=cfg, root=root)
        baseline_rmse = _extract_baseline_rmse(champion)

    report = dict(
        atmos_eda.check_model_drift(
            matured_forecasts=matured,
            actuals_df=actuals_df,
            baseline_rmse=baseline_rmse,
            ratio_threshold=ratio_threshold,
        )
    )
    events: list[DriftEvent] = []
    now_iso = datetime.now(UTC).isoformat()
    for row in report["rows"]:
        if row["status"] == "DRIFT":
            event = DriftEvent(
                time_utc=now_iso,
                metric=str(row["metric"]),
                drift_type="model_drift",
                score=float(row["ratio"]),
                threshold=float(ratio_threshold),
                action_taken="trigger_retrain",
            )
            events.append(event)
            if log_events:
                log_drift_event(event, base_dir=ledger_dir)
    return {**report, "events": events}


def alert_team_on_drift(
    events: list[DriftEvent],
    ledger_dir: Path | None = None,
    push: bool = False,
) -> dict[str, Any]:
    for event in events:
        log_drift_event(event, base_dir=ledger_dir)
    if push and events:
        sync_ledger_to_store(
            local_dir=ledger_dir.parent if ledger_dir is not None else None
        )
    summary = (
        "; ".join(
            f"{e.drift_type}:{e.metric}={e.score:.3f} (thr={e.threshold:.3f}, action={e.action_taken})"
            for e in events
        )
        if events
        else "No drift events."
    )
    if events:
        logger.warning("Drift alert (%d event(s)): %s", len(events), summary)
    return {
        "logged": len(events),
        "pushed": bool(push and events),
        "summary": summary,
    }
