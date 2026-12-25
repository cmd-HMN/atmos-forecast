from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request, status
from fastapi.responses import FileResponse, Response

from api.github_sync import fetch_github_report_chart, fetch_github_report_text
from api.state import ApiState
from common.exceptions import DataMissingError

router = APIRouter(prefix="/api", tags=["dashboard"])


def _get_state(request: Request) -> ApiState:
    return request.app.state.api_state


@router.get("/health")
def get_health(request: Request) -> dict[str, Any]:
    return _get_state(request).health_payload()


@router.get("/models")
def get_models(request: Request) -> dict[str, Any]:
    return _get_state(request).models_payload()


@router.get("/forecast")
def get_forecast(
    request: Request,
    limit: int = Query(default=216, ge=1, le=2000),
    hours: int = Query(default=24, ge=1, le=168),
    family: Literal["auto", "baseline", "statistical", "deep", "gbdt", "hybrid"] | None = Query(
        default=None
    ),
) -> dict[str, Any]:
    try:
        return _get_state(request).forecast_payload(
            limit=limit, family=family, hours=hours
        )
    except DataMissingError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Requested model family or forecast artifacts are not available.",
        ) from exc


@router.get("/report")
def get_report(request: Request) -> dict[str, Any]:
    return _get_state(request).report_payload()


@router.get("/github-report")
def get_github_report() -> dict[str, Any]:
    markdown = fetch_github_report_text()
    if not markdown:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="GitHub reports fallback is not available.",
        )
    return {"markdown": markdown}


@router.get("/report/chart")
def get_report_chart(request: Request) -> Response:
    chart_path = _get_state(request).reports_dir / "latest_forecast.png"
    if chart_path.is_file():
        return FileResponse(chart_path, media_type="image/png")
    fallback = fetch_github_report_chart()
    if fallback:
        return Response(content=fallback, media_type="image/png")
    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail="Forecast chart not generated yet.",
    )


@router.get("/alerts")
def get_alerts(
    request: Request,
    hours: int = Query(default=24, ge=1, le=168),
) -> dict[str, Any]:
    return _get_state(request).alerts_payload(hours=hours)


@router.get("/drift")
def get_drift(
    request: Request,
    limit: int = Query(default=50, ge=1, le=500),
) -> dict[str, Any]:
    return _get_state(request).drift_payload(limit=limit)


@router.get("/insights")
def get_insights(request: Request) -> dict[str, Any]:
    return _get_state(request).insights_payload()
