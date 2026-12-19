FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1 \
    UV_NO_DEV=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

COPY pyproject.toml uv.lock sample.config.yaml ./
COPY atmos ./atmos
COPY common ./common
COPY data ./data
COPY eda ./eda
COPY preprocessing ./preprocessing
COPY model ./model
COPY tools ./tools
COPY agents ./agents
COPY api ./api
COPY assets ./assets
COPY reports ./reports

RUN cp sample.config.yaml config.yaml && uv sync --frozen --no-dev

EXPOSE 7860

CMD ["uv", "run", "--no-dev", "uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "7860"]
