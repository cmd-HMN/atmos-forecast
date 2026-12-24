from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from api.routes.read import router as read_router
from api.routes.trigger import router as trigger_router
from api.state import ApiState

DEFAULT_ORIGINS = (
    "https://hafiz-muhammad-noor.site,"
    "https://weather.hafiz0muhmmadnoro.site,"
    "http://localhost:3000,"
    "http://localhost:5173"
)


def _parse_origins() -> list[str]:
    raw = (os.getenv("ALLOWED_ORIGINS") or DEFAULT_ORIGINS).strip()
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


def create_app(
    root: Path | None = None,
    bootstrap: bool = True,
) -> FastAPI:
    api_state = ApiState(root=root)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.api_state = api_state
        bootstrap_task: asyncio.Task[None] | None = None
        if bootstrap:
            bootstrap_task = asyncio.create_task(
                asyncio.to_thread(api_state.bootstrap_from_store)
            )
        yield
        if bootstrap_task is not None and not bootstrap_task.done():
            bootstrap_task.cancel()

    app = FastAPI(
        title="AgentWeather (atmos) API",
        version="0.1.0",
        description="Serverless forecasting, LangGraph agent briefings, drift, and explainability API for HuggingFace Spaces.",
        lifespan=lifespan,
    )
    app.state.api_state = api_state

    origins = _parse_origins()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    app.include_router(read_router)
    app.include_router(trigger_router)

    if api_state.assets_dir.is_dir():
        app.mount(
            "/assets",
            StaticFiles(directory=str(api_state.assets_dir)),
            name="assets",
        )

    @app.get("/")
    def root_index() -> dict[str, object]:
        return {
            "service": "AgentWeather (atmos) API",
            "docs": "/docs",
            "health": "/api/health",
            "endpoints": [
                "/api/models",
                "/api/forecast",
                "/api/report",
                "/api/report/chart",
                "/api/alerts",
                "/api/drift",
                "/api/insights",
            ],
        }

    return app


app = create_app(
    bootstrap=(os.getenv("ATMOS_SKIP_BOOTSTRAP", "").strip().lower() != "true")
)
