from __future__ import annotations

import importlib
import os
from typing import Any

import uvicorn

from api.app import app as fastapi_app


def _optional_gpu_decorator() -> Any:
    try:
        spaces: Any = importlib.import_module("spaces")
        return spaces.GPU
    except ImportError:
        return lambda fn: fn


def build_hf_app() -> Any:
    os.environ["GRADIO_SSR_MODE"] = "false"
    try:
        gr: Any = importlib.import_module("gradio")
    except ImportError:
        return fastapi_app

    fastapi_app.router.routes = [
        route
        for route in fastapi_app.router.routes
        if getattr(route, "path", None) != "/"
    ]

    gpu_dec = _optional_gpu_decorator()

    @gpu_dec
    def check_runtime() -> str:
        return "AgentWeather (atmos) API is running."

    with gr.Blocks(title="AgentWeather (atmos) API") as demo:
        gr.Markdown(
            "# AgentWeather (atmos) API\n\n"
            "FastAPI backend for Lahore 24h weather & AQI forecasting, "
            "LangGraph agents, drift monitoring, and SHAP/LIME explainability.\n\n"
            "- **Swagger Docs:** `/docs`\n"
            "- **Health:** `/api/health`\n"
            "- **Models:** `/api/models`\n"
            "- **24h Forecast:** `/api/forecast` (supports `?family=baseline|statistical`)\n"
            "- **Daily Report:** `/api/report` & `/api/report/chart`\n"
            "- **Active Alerts:** `/api/alerts`\n"
            "- **Drift & Failure Log:** `/api/drift`\n"
            "- **EDA & SHAP/LIME Insights:** `/api/insights`\n"
        )
        status_btn = gr.Button("Check Runtime Status")
        status_out = gr.Textbox(label="Status", interactive=False)
        status_btn.click(fn=check_runtime, inputs=[], outputs=[status_out])

    return gr.mount_gradio_app(fastapi_app, demo, path="/", ssr_mode=False)


app = build_hf_app()


def main() -> None:
    port = int(os.getenv("PORT", "7860"))
    host = os.getenv("HOST", "0.0.0.0")
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
