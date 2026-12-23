# Combined API + worker service for single-container deploys (e.g. Render Web Service).
# Runs Alembic migrations once, then supervises Uvicorn (0.0.0.0:$PORT) and worker.py.
# Note: headless Chromium can spike RAM; monitor usage on 512 MB free plans.
FROM public.ecr.aws/docker/library/python:3.13-slim
COPY --from=ghcr.io/astral-sh/uv:0.8 /uv /bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_FROZEN=1 UV_NO_DEV=1 \
    UV_PYTHON_DOWNLOADS=never DATA_DIR=/tmp/data PLAYWRIGHT_BROWSERS_PATH=/ms-playwright
COPY pyproject.toml uv.lock ./
RUN uv sync --no-install-project
RUN uv run --no-sync playwright install --with-deps chromium
COPY . .
RUN uv sync
CMD ["uv", "run", "--no-sync", "python", "start.py"]
