from __future__ import annotations

import importlib
import os
from typing import Any

import uvicorn

from api.app import app as fastapi_app


def build_hf_app() -> Any:
    try:
        gr: Any = importlib.import_module("gradio")
    except ImportError:
        return fastapi_app

    fastapi_app.router.routes = [
        route
        for route in fastapi_app.router.routes
        if getattr(route, "path", None) != "/"
    ]

    with gr.Blocks(title="AgentWeather (atmos) API") as demo:
        gr.Markdown(
            "# AgentWeather (atmos) API\n\n"
            "FastAPI backend for Lahore 24h weather & AQI forecasting, "
            "LangGraph agents, drift monitoring, and SHAP/LIME explainability.\n\n"
            "- **Swagger Docs:** `/docs`\n"
            "- **Health:** `/api/health`\n"
            "- **24h Forecast:** `/api/forecast`\n"
            "- **Daily Report:** `/api/report` & `/api/report/chart`\n"
            "- **Active Alerts:** `/api/alerts`\n"
            "- **Drift & Failure Log:** `/api/drift`\n"
            "- **EDA & SHAP/LIME Insights:** `/api/insights`\n"
        )
    return gr.mount_gradio_app(fastapi_app, demo, path="/")


def main() -> None:
    port = int(os.getenv("PORT", "7860"))
    host = os.getenv("HOST", "0.0.0.0")
    uvicorn.run(build_hf_app(), host=host, port=port)


if __name__ == "__main__":
    main()
