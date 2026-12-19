from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, status

from api.auth import verify_cron_key
from api.state import ApiState
from atmos import agents as atmos_agents
from atmos import data as atmos_data
from atmos import preprocess as atmos_preprocess
from common.exceptions import PipelineError
from data.core.exceptions import DataFetchError, DataValidationError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/trigger", tags=["cron"])


def _execute_pipeline(
    api_state: ApiState,
    trigger: str,
    retrain_on_drift: bool,
) -> None:
    try:
        atmos_data.live(use_rich=False)
    except (
        RuntimeError,
        ValueError,
        OSError,
        PipelineError,
        DataValidationError,
        DataFetchError,
    ) as exc:
        logger.warning("Live fetch step skipped during %s trigger: %s", trigger, exc)

    try:
        atmos_preprocess.run_preprocessing(
            stage="all",
            skip_plots=True,
            write_readme=False,
            use_rich=False,
        )
    except (
        RuntimeError,
        ValueError,
        OSError,
        PipelineError,
        DataValidationError,
        DataFetchError,
    ) as exc:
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
