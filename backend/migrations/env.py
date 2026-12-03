"""Alembic entry point for the project-owned SQLite database."""

import os
from pathlib import Path

from alembic import context
from backend.app.store import engine_for, metadata


def run(connection):
    context.configure(connection=connection, target_metadata=metadata)
    with context.begin_transaction():
        context.run_migrations()


provided = context.config.attributes.get("connection")
if provided is not None:
    run(provided)
else:
    root = Path(__file__).resolve().parents[2]
    path = Path(os.environ.get("SEMANTIC_DB", root / "data" / "semantic.sqlite3"))
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = engine_for(path)
    with engine.connect() as connection:
        run(connection)
    engine.dispose()
