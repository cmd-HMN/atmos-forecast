from __future__ import annotations

import asyncio
import logging
import re
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, status

from api.auth import verify_cron_key
from api.github_sync import sync_reports_to_github
from api.state import ApiState
from atmos import agents as atmos_agents
from atmos import data as atmos_data
from atmos import preprocess as atmos_preprocess
from common.exceptions import PipelineError
from data.core.exceptions import DataFetchError, DataValidationError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/trigger", tags=["cron"])


_BACKFILL_RE = re.compile(r"--start\s+(\d{4}-\d{2}-\d{2})\s+--end\s+(\d{4}-\d{2}-\d{2})")


_RECOVERABLE_ERRORS = (
    RuntimeError,
    ValueError,
    OSError,
    PipelineError,
    DataValidationError,
    DataFetchError,
)


def _auto_backfill_if_needed(exc: Exception) -> bool:
    match = _BACKFILL_RE.search(str(exc))
    if not match:
        return False
    start_date, end_date = match.group(1), match.group(2)
    logger.warning(
        "Hourly continuity gap detected; auto-backfilling %s to %s",
        start_date,
        end_date,
    )
    atmos_data.history(start=start_date, end=end_date, use_rich=False)
    try:
        atmos_data.push_dataset(subdirs=["raw"], use_rich=False)
    except _RECOVERABLE_ERRORS as push_exc:
        logger.warning("Failed to push backfilled raw data: %s", push_exc)
    return True


def _execute_pipeline(
    api_state: ApiState,
    trigger: str,
    retrain_on_drift: bool,
) -> None:
    try:
        live_pull_ok = True
        try:
            atmos_data.pull_dataset(subdirs=["live"], use_rich=False)
        except _RECOVERABLE_ERRORS as pull_exc:
            live_pull_ok = False
            logger.warning("Pre-fetch live pull skipped: %s", pull_exc)
        atmos_data.live(use_rich=False)
        if live_pull_ok:
            try:
                atmos_data.push_dataset(subdirs=["live"], use_rich=False)
            except _RECOVERABLE_ERRORS as push_exc:
                logger.warning("Failed to push live data to Hopsworks: %s", push_exc)
        else:
            logger.warning(
                "Skipping live push to Hopsworks because pre-fetch live pull failed."
            )
    except _RECOVERABLE_ERRORS as exc:
        logger.warning("Live fetch step skipped during %s trigger: %s", trigger, exc)

    try:
        atmos_preprocess.run_preprocessing(
            stage="all",
            skip_plots=True,
            write_readme=False,
            use_rich=False,
        )
    except _RECOVERABLE_ERRORS as exc:
        if _auto_backfill_if_needed(exc):
            try:
                atmos_preprocess.run_preprocessing(
                    stage="all",
                    skip_plots=True,
                    write_readme=False,
                    use_rich=False,
                )
            except _RECOVERABLE_ERRORS as retry_exc:
                logger.warning(
                    "Preprocess retry skipped during %s trigger: %s",
                    trigger,
                    retry_exc,
                )
        else:
            logger.warning("Preprocess step skipped during %s trigger: %s", trigger, exc)

    atmos_agents.run_agents(
        trigger=trigger,
        root=api_state.root,
        ledger_dir=api_state.ledger_dir,
        reports_dir=api_state.reports_dir,
        pull_ledger=True,
        push=True,
        retrain_on_drift=retrain_on_drift,
        use_llm=True,
        use_rich=False,
    )

    if trigger == "daily":
        try:
            sync_reports_to_github(api_state.reports_dir)
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            logger.warning("GitHub report sync failed after %s trigger: %s", trigger, exc)


async def _run_guarded_job(
    api_state: ApiState,
    job_name: str,
    trigger: str,
    retrain_on_drift: bool,
) -> None:
    try:
        await asyncio.to_thread(
            _execute_pipeline,
            api_state,
            trigger,
            retrain_on_drift,
        )
        api_state.last_status = "ok"
        api_state.last_error = None
    except Exception as exc:
        logger.exception("Background job '%s' failed", job_name)
        api_state.last_status = "error"
        api_state.last_error = f"{type(exc).__name__}: {exc}"
    finally:
        api_state.last_job = job_name
        api_state.last_run_utc = datetime.now(UTC).isoformat()
        api_state.running_job = None
        if api_state.lock.locked():
            api_state.lock.release()


async def _schedule_trigger(
    request: Request,
    background_tasks: BackgroundTasks,
    job_name: str,
    trigger: str,
    retrain_on_drift: bool,
) -> dict[str, Any]:
    api_state: ApiState = request.app.state.api_state
    if api_state.lock.locked():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Job '{api_state.running_job}' is already running.",
        )
    await api_state.lock.acquire()
    api_state.running_job = job_name
    background_tasks.add_task(
        _run_guarded_job,
        api_state,
        job_name,
        trigger,
        retrain_on_drift,
    )
    return {
        "status": "accepted",
        "job": job_name,
        "trigger": trigger,
        "retrain_on_drift": retrain_on_drift,
        "accepted_at_utc": datetime.now(UTC).isoformat(),
    }


@router.post(
    "/hourly",
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(verify_cron_key)],
)
async def trigger_hourly(
    request: Request,
    background_tasks: BackgroundTasks,
) -> dict[str, Any]:
    return await _schedule_trigger(
        request,
        background_tasks,
        job_name="hourly",
        trigger="hourly",
        retrain_on_drift=False,
    )


@router.post(
    "/daily",
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(verify_cron_key)],
)
async def trigger_daily(
    request: Request,
    background_tasks: BackgroundTasks,
) -> dict[str, Any]:
    return await _schedule_trigger(
        request,
        background_tasks,
        job_name="daily",
        trigger="daily",
        retrain_on_drift=True,
    )
