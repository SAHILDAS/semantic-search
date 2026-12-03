# Running and verifying SemanticSearch

Run commands from the repository root. Follow the README for the two-process local setup. The development server proxies `/api` to FastAPI. Set `SEMANTIC_DB` and `HF_HOME` in the environment to override default storage. `.env.example` documents the supported settings. The app applies Alembic migrations at startup.

The encoder loads cached weights and uses CPU inference. The explicit `backend/.venv/bin/python -m backend.app.embedding` command downloads the pinned model revision. Normal inference stays offline. Keyword and BM25 can query existing passages while the model cache is unavailable. Embedding operations return a setup error in that state.

## Docker Compose

```bash
docker compose build
docker compose run --rm backend /opt/venv/bin/python -m backend.app.embedding
docker compose up
```

Open [the dashboard](http://127.0.0.1:5173). Compose publishes the dashboard on IPv4 loopback. The database and cached model have separate named volumes. Stop the stack with `docker compose down`. Back up the database before removing its volume.

## Tests and experiments

```bash
backend/.venv/bin/ruff check backend experiments
backend/.venv/bin/python -m experiments.fundamentals
backend/.venv/bin/python -m pytest -q backend/tests
SEMANTIC_REAL_MODEL=1 backend/.venv/bin/python -m pytest -q backend/tests
backend/.venv/bin/python -m experiments.real_model
npm --prefix frontend test
npm --prefix frontend run build
```

Use the same exported `HF_HOME` for the download, tests, and benchmark. The real-model benchmark writes a local JSON report to `.runtime/benchmark-report.json`. Standard CI runs the deterministic fixtures. For a controlled CPU comparison, record thread settings, CPU model, and versions.
