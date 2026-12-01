# One image for training, the API and the MLflow server (same pinned dependencies).
FROM python:3.12-slim

# libgomp1: OpenMP runtime needed by LightGBM. git: commit hash in run metadata.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 git \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.12.23 /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PATH="/app/.venv/bin:$PATH"

# Dependencies first, so that code changes do not rebuild this layer.
COPY pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --locked --no-dev --no-install-project

COPY config ./config
COPY src ./src
COPY data/fixtures ./data/fixtures
RUN uv sync --locked --no-dev

EXPOSE 8000 5000
CMD ["uvicorn", "pm25.serve.app:app", "--host", "0.0.0.0", "--port", "8000"]
