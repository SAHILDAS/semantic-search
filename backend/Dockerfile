FROM ghcr.io/astral-sh/uv:0.10 AS uv
FROM python:3.12-slim
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_PROJECT_ENVIRONMENT=/opt/venv HF_HOME=/cache/huggingface \
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 SEMANTIC_DB=/data/semantic.sqlite3
COPY backend/pyproject.toml backend/uv.lock ./backend/
RUN uv sync --project backend --locked --no-dev
COPY backend/ ./backend/
COPY datasets/ ./datasets/
CMD ["/opt/venv/bin/python", "-m", "uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
