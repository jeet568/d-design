# API-only service for Render Web Service (Railway runs Dockerfile.worker separately).
# Supervises Uvicorn (0.0.0.0:$PORT) without Playwright/Chromium or worker.py.
FROM public.ecr.aws/docker/library/python:3.13-slim
COPY --from=ghcr.io/astral-sh/uv:0.8 /uv /bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_FROZEN=1 UV_NO_DEV=1 \
    UV_PYTHON_DOWNLOADS=never DATA_DIR=/tmp/data
COPY pyproject.toml uv.lock ./
RUN uv sync --no-install-project
COPY . .
RUN uv sync
CMD ["uv", "run", "--no-sync", "python", "start.py"]
