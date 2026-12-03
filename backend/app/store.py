"""SQLite schema and transactions for the local application."""

from datetime import UTC, datetime

from sqlalchemy import (
    JSON,
    URL,
    Column,
    ForeignKey,
    Integer,
    LargeBinary,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
    create_engine,
    event,
)

metadata = MetaData()

collections = Table(
    "collections",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("name", String(100), nullable=False),
    Column("description", Text, nullable=False),
    Column("fingerprint", String, nullable=False),
    Column("dimension", Integer, nullable=False),
    Column("version", Integer, nullable=False, default=0),
    Column("created_at", String, nullable=False),
    sqlite_autoincrement=True,
)
documents = Table(
    "documents",
    metadata,
    Column("id", Integer, primary_key=True),
    Column(
        "collection_id",
        ForeignKey("collections.id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("name", String, nullable=False),
    Column("file_type", String, nullable=False),
    Column("size", Integer, nullable=False),
    Column("content_hash", String, nullable=False),
    Column("text_length", Integer, nullable=False),
    Column("chunk_count", Integer, nullable=False),
    Column("duration_ms", Integer, nullable=False),
    Column("created_at", String, nullable=False),
    UniqueConstraint("collection_id", "content_hash"),
    sqlite_autoincrement=True,
)
chunks = Table(
    "chunks",
    metadata,
    Column("id", Integer, primary_key=True),
    Column(
        "document_id", ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    ),
    Column("sequence", Integer, nullable=False),
    Column("content", Text, nullable=False),
    Column("page", Integer),
    Column("char_start", Integer, nullable=False),
    Column("char_end", Integer, nullable=False),
    Column("token_count", Integer, nullable=False),
    Column("vector", LargeBinary, nullable=False),
    UniqueConstraint("document_id", "sequence"),
    sqlite_autoincrement=True,
)
evaluations = Table(
    "evaluations",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("created_at", String, nullable=False),
    Column("report", JSON, nullable=False),
)


def now():
    return datetime.now(UTC).isoformat()


def engine_for(path):
    engine = create_engine(
        URL.create("sqlite", database=str(path)), connect_args={"timeout": 15}
    )

    @event.listens_for(engine, "connect")
    def configure(connection, _):
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA journal_mode=WAL")

    return engine
