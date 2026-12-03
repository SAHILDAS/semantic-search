"""Local, single-user SemanticSearch API."""

import hashlib
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from threading import BoundedSemaphore
from time import perf_counter
from typing import Annotated, Literal

from alembic import command
from alembic.config import Config
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, StringConstraints, model_validator
from sqlalchemy import delete, func, insert, select, update
from sqlalchemy.exc import IntegrityError

from .embedding import Encoder
from .ingest import MAX_FILE, chunk, extract
from .retrieval import metrics, similarity
from .search import Search
from .store import chunks, collections, documents, engine_for, evaluations, now

ROOT = Path(__file__).resolve().parents[2]
METHODS = ("keyword", "tfidf", "bm25", "semantic", "numpy", "hybrid")
Method = Literal["keyword", "tfidf", "bm25", "semantic", "numpy", "hybrid"]
TextInput = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)
]


class CollectionInput(BaseModel):
    name: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)
    ]
    description: str = Field("", max_length=1000)


class Settings(BaseModel):
    collection_id: int
    document_id: int | None = None
    query: TextInput
    method: Method = "hybrid"
    top_k: int = Field(5, ge=1, le=50)
    candidate_k: int = Field(50, ge=1, le=200)
    rrf_k: int = Field(60, ge=1, le=200)
    metric: Literal["cosine", "euclidean", "manhattan"] = "cosine"
    min_similarity: float = Field(-1, ge=-1, le=1)

    @model_validator(mode="after")
    def candidates_cover_results(self):
        if self.candidate_k < self.top_k:
            raise ValueError("Candidate count must be at least Top-K")
        return self


class Comparison(Settings):
    methods: list[Method] = Field(min_length=2, max_length=6)


class Pair(BaseModel):
    first: TextInput
    second: TextInput


class SingleText(BaseModel):
    text: TextInput


class EvaluationInput(BaseModel):
    methods: list[Method] = Field(
        default_factory=lambda: ["bm25", "semantic", "hybrid"],
        min_length=1,
        max_length=6,
    )
    top_k: int = Field(5, ge=1, le=25)


def create_app(db_path=None, encoder=None):
    path = Path(
        db_path or os.environ.get("SEMANTIC_DB", ROOT / "data" / "semantic.sqlite3")
    )
    engine = engine_for(path)
    encoder = encoder or Encoder()
    search = Search(encoder)
    ingestion = BoundedSemaphore(1)

    @asynccontextmanager
    async def lifespan(_):
        path.parent.mkdir(parents=True, exist_ok=True)
        config = Config(str(ROOT / "backend" / "alembic.ini"))
        with engine.begin() as connection:
            config.attributes["connection"] = connection
            command.upgrade(config, "head")
        yield
        engine.dispose()

    api = FastAPI(
        title="SemanticSearch",
        version="0.1.0",
        lifespan=lifespan,
        max_body_size=MAX_FILE + 65536,
    )
    local_origins = {
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    }

    @api.middleware("http")
    async def local_writes(request: Request, call_next):
        if request.method in {"POST", "PATCH", "DELETE"}:
            origin = request.headers.get("origin")
            if origin is not None and origin not in local_origins:
                return JSONResponse(
                    {"detail": "Use the local SemanticSearch dashboard"}, 403
                )
        return await call_next(request)

    api.add_middleware(
        CORSMiddleware,
        allow_origins=sorted(local_origins),
        allow_methods=["GET", "POST", "PATCH", "DELETE"],
        allow_headers=["Content-Type"],
    )
    prefix = "/api/v1"

    def get(connection, table, item_id):
        row = (
            connection.execute(select(table).where(table.c.id == item_id))
            .mappings()
            .first()
        )
        if row is None:
            raise HTTPException(404, "Record not found")
        return dict(row)

    def collection(connection, item_id):
        row = get(connection, collections, item_id)
        if (
            row["fingerprint"] != encoder.fingerprint
            or row["dimension"] != encoder.dimension
        ):
            raise HTTPException(
                409, "Collection uses a different embedding configuration"
            )
        return row

    def add_collection(connection, values):
        return connection.execute(
            insert(collections).values(
                **values,
                fingerprint=encoder.fingerprint,
                dimension=encoder.dimension,
                created_at=now(),
            )
        ).inserted_primary_key[0]

    def build_document(name, data, size, overlap, strategy):
        start = perf_counter()
        try:
            pages, length = extract(name, data)
            pieces = chunk(pages, encoder.token_count, size, overlap, strategy)
            vectors = encoder.encode([piece["content"] for piece in pieces])
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except (OSError, RuntimeError) as exc:
            raise HTTPException(
                503, "Local encoder is unavailable. See the setup guide."
            ) from exc
        fields = {
            "name": name,
            "file_type": Path(name).suffix.lower(),
            "size": len(data),
            "content_hash": hashlib.sha256(data).hexdigest(),
            "text_length": length,
            "chunk_count": len(pieces),
            "duration_ms": round((perf_counter() - start) * 1000),
            "created_at": now(),
        }
        records = [
            dict(**piece, sequence=i, vector=vector.astype("<f4", copy=False).tobytes())
            for i, (piece, vector) in enumerate(zip(pieces, vectors, strict=True))
        ]
        return fields, records

    def persist(connection, collection_id, fields, records):
        document_id = connection.execute(
            insert(documents).values(
                **fields,
                collection_id=collection_id,
            )
        ).inserted_primary_key[0]
        connection.execute(
            insert(chunks),
            [dict(record, document_id=document_id) for record in records],
        )
        return document_id

    def bump(connection, collection_id):
        connection.execute(
            update(collections)
            .where(collections.c.id == collection_id)
            .values(version=collections.c.version + 1)
        )

    def snapshot(settings):
        with engine.connect() as connection:
            connection.exec_driver_sql("BEGIN")
            row = collection(connection, settings.collection_id)
            if settings.document_id is not None:
                document = get(connection, documents, settings.document_id)
                if document["collection_id"] != row["id"]:
                    raise HTTPException(404, "Document is outside this collection")
            return row, search.snapshot(connection, row, settings.document_id)

    def run(row, rows, settings, method, document_level=False):
        try:
            return search.run(row, rows, settings, method, document_level)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except (OSError, RuntimeError) as exc:
            raise HTTPException(
                503, "The local retrieval engine is unavailable"
            ) from exc

    @api.get(f"{prefix}/health")
    def health():
        return {
            "status": "ok",
            "fingerprint": encoder.fingerprint,
            "dimension": encoder.dimension,
        }

    @api.get(f"{prefix}/collections")
    def list_collections():
        with engine.connect() as connection:
            statement = (
                select(
                    collections,
                    func.count(func.distinct(documents.c.id)).label("documents"),
                    func.count(chunks.c.id).label("chunks"),
                )
                .select_from(
                    collections.outerjoin(
                        documents, documents.c.collection_id == collections.c.id
                    ).outerjoin(chunks, chunks.c.document_id == documents.c.id)
                )
                .group_by(collections.c.id)
                .order_by(collections.c.id)
            )
            return [dict(row) for row in connection.execute(statement).mappings()]

    @api.post(f"{prefix}/collections", status_code=201)
    def create_collection(payload: CollectionInput):
        with engine.begin() as connection:
            item_id = add_collection(connection, payload.model_dump())
            return get(connection, collections, item_id)

    @api.get(f"{prefix}/collections/{{item_id}}")
    def read_collection(item_id: int):
        with engine.connect() as connection:
            return get(connection, collections, item_id)

    @api.patch(f"{prefix}/collections/{{item_id}}")
    def rename_collection(item_id: int, payload: CollectionInput):
        with engine.begin() as connection:
            connection.execute(
                update(collections)
                .where(collections.c.id == item_id)
                .values(**payload.model_dump())
            )
            return get(connection, collections, item_id)

    @api.delete(f"{prefix}/collections/{{item_id}}", status_code=204)
    def remove_collection(item_id: int):
        with engine.begin() as connection:
            get(connection, collections, item_id)
            connection.execute(delete(collections).where(collections.c.id == item_id))

    @api.get(f"{prefix}/collections/{{item_id}}/documents")
    def list_documents(item_id: int):
        with engine.connect() as connection:
            get(connection, collections, item_id)
            statement = select(documents).where(documents.c.collection_id == item_id)
            return [
                dict(row)
                for row in connection.execute(
                    statement.order_by(documents.c.id)
                ).mappings()
            ]

    @api.post(f"{prefix}/collections/{{item_id}}/documents", status_code=201)
    def upload(
        item_id: int,
        file: Annotated[UploadFile, File()],
        size: int = 96,
        overlap: int = 16,
        strategy: Literal["fixed", "sentence"] = "fixed",
    ):
        if not 8 <= size <= 180 or not 0 <= overlap < size:
            raise HTTPException(
                422, "Use a chunk size of 8–180 words and a smaller overlap"
            )
        data = file.file.read(MAX_FILE + 1)
        if len(data) > MAX_FILE:
            raise HTTPException(413, "File exceeds 8 MiB")
        name = Path((file.filename or "").replace(chr(92), "/")).name[:250]
        digest = hashlib.sha256(data).hexdigest()
        with engine.connect() as connection:
            collection(connection, item_id)
            if (
                connection.scalar(
                    select(documents.c.id).where(
                        documents.c.collection_id == item_id,
                        documents.c.content_hash == digest,
                    )
                )
                is not None
            ):
                raise HTTPException(409, "Document is already in this collection")
        if not ingestion.acquire(blocking=False):
            raise HTTPException(
                429, "Another ingestion is in progress. Try again shortly."
            )
        try:
            fields, records = build_document(name, data, size, overlap, strategy)
            with engine.begin() as connection:
                connection.exec_driver_sql("BEGIN IMMEDIATE")
                collection(connection, item_id)
                document_id = persist(connection, item_id, fields, records)
                bump(connection, item_id)
                return get(connection, documents, document_id)
        except IntegrityError as exc:
            raise HTTPException(409, "Document is already in this collection") from exc
        finally:
            ingestion.release()

    @api.get(f"{prefix}/documents/{{item_id}}/chunks")
    def document_chunks(item_id: int):
        with engine.connect() as connection:
            get(connection, documents, item_id)
            columns = [column for column in chunks.c if column.name != "vector"]
            statement = (
                select(*columns)
                .where(chunks.c.document_id == item_id)
                .order_by(chunks.c.sequence)
            )
            return [dict(row) for row in connection.execute(statement).mappings()]

    @api.delete(f"{prefix}/documents/{{item_id}}", status_code=204)
    def remove_document(item_id: int):
        with engine.begin() as connection:
            connection.exec_driver_sql("BEGIN IMMEDIATE")
            document = get(connection, documents, item_id)
            connection.execute(delete(documents).where(documents.c.id == item_id))
            bump(connection, document["collection_id"])

    @api.get(f"{prefix}/search/methods")
    def methods():
        return METHODS

    @api.post(f"{prefix}/search")
    def query(settings: Settings):
        row, rows = snapshot(settings)
        return run(row, rows, settings, settings.method)

    @api.post(f"{prefix}/search/compare")
    def compare(settings: Comparison):
        methods = list(dict.fromkeys(settings.methods))
        if len(methods) < 2:
            raise HTTPException(422, "Select at least two distinct retrieval methods")
        row, rows = snapshot(settings)
        results = [run(row, rows, settings, method) for method in methods]
        sets = [{result["id"] for result in entry["results"]} for entry in results]
        return {"runs": results, "shared_chunks": len(set.intersection(*sets))}

    def index_status(item_id, rebuild=False):
        settings = Settings(collection_id=item_id, query="index")
        row, rows = snapshot(settings)
        index, duration = search.index(
            (item_id, row["version"], None), rows, rebuild=rebuild
        )
        return {
            "type": "FAISS IndexFlatIP",
            "status": "ready",
            "version": row["version"],
            "vectors": index.ntotal,
            "dimension": encoder.dimension,
            "duration_ms": duration,
            "fingerprint": encoder.fingerprint,
        }

    @api.get(f"{prefix}/collections/{{item_id}}/index")
    def read_index(item_id: int):
        return index_status(item_id)

    @api.post(f"{prefix}/collections/{{item_id}}/index/rebuild")
    def rebuild_index(item_id: int):
        return index_status(item_id, True)

    def generate(texts):
        start = perf_counter()
        try:
            vectors = encoder.encode(texts)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except (OSError, RuntimeError) as exc:
            raise HTTPException(
                503, "Local encoder is unavailable. See the setup guide."
            ) from exc
        return {
            "fingerprint": encoder.fingerprint,
            "dimension": encoder.dimension,
            "duration_ms": round((perf_counter() - start) * 1000, 3),
            "vectors": [
                {
                    "text": text,
                    "preview": vector[:12].tolist(),
                    "magnitude": similarity(vector, vector)["dot"] ** 0.5,
                    "normalized": True,
                }
                for text, vector in zip(texts, vectors, strict=True)
            ],
        }, vectors

    @api.post(f"{prefix}/embeddings/generate")
    def embed(payload: SingleText):
        return generate([payload.text])[0]

    @api.post(f"{prefix}/embeddings/compare")
    def embedding_compare(payload: Pair):
        response, vectors = generate([payload.first, payload.second])
        return dict(**response, similarity=similarity(*vectors))

    def dataset():
        return json.loads(
            (ROOT / "datasets" / "benchmark.json").read_text(encoding="utf-8")
        )

    @api.post(f"{prefix}/collections/sample", status_code=201)
    def sample():
        benchmark = dataset()
        records = [
            build_document(
                f"{entry['id']}.txt", entry["text"].encode(), 96, 16, "fixed"
            )
            for entry in benchmark["documents"]
        ]
        with engine.begin() as connection:
            item_id = add_collection(
                connection,
                {
                    "name": "Retrieval sample",
                    "description": "Synthetic technical passages for exploring search.",
                },
            )
            for fields, pieces in records:
                persist(connection, item_id, fields, pieces)
            bump(connection, item_id)
            return get(connection, collections, item_id)

    @api.get(f"{prefix}/evaluations/datasets")
    def list_datasets():
        benchmark = dataset()
        return [
            {
                "version": benchmark["version"],
                "queries": len(benchmark["queries"]),
                "documents": len(benchmark["documents"]),
            }
        ]

    @api.get(f"{prefix}/evaluations")
    def list_evaluations():
        with engine.connect() as connection:
            return [
                dict(row)
                for row in connection.execute(
                    select(evaluations).order_by(evaluations.c.id.desc()).limit(20)
                ).mappings()
            ]

    @api.get(f"{prefix}/evaluations/{{item_id}}")
    def evaluation(item_id: int):
        with engine.connect() as connection:
            return get(connection, evaluations, item_id)

    @api.post(f"{prefix}/evaluations/run")
    def evaluate(payload: EvaluationInput):
        from statistics import mean, median, quantiles

        from numpy import frombuffer

        benchmark = dataset()
        rows = []
        for i, entry in enumerate(benchmark["documents"], 1):
            fields, pieces = build_document(
                f"{entry['id']}.txt", entry["text"].encode(), 96, 16, "fixed"
            )
            for record in pieces:
                rows.append(
                    dict(
                        **record,
                        id=len(rows) + 1,
                        document_id=i,
                        document_name=fields["name"],
                    )
                )
        if any(
            frombuffer(row["vector"], dtype="<f4").size != encoder.dimension
            for row in rows
        ):
            raise HTTPException(503, "Benchmark vectors have incompatible dimensions")
        report = {
            "dataset": benchmark["version"],
            "model": encoder.fingerprint,
            "top_k": payload.top_k,
            "corpus_documents": len(benchmark["documents"]),
            "runs": [],
        }
        benchmark_collection = {"id": "benchmark", "version": benchmark["version"]}
        _, report["index_build_ms"] = search.index(
            ("benchmark", benchmark["version"], None), rows, rebuild=True
        )
        for method in dict.fromkeys(payload.methods):
            items = []
            warmup = Settings(
                collection_id=0, query="retrieval warmup", top_k=payload.top_k
            )
            run(benchmark_collection, rows, warmup, method, document_level=True)
            for entry in benchmark["queries"]:
                settings = Settings(
                    collection_id=0, query=entry["query"], top_k=payload.top_k
                )
                result = run(
                    benchmark_collection, rows, settings, method, document_level=True
                )
                retrieved = [
                    Path(hit["document_name"]).stem for hit in result["results"]
                ]
                items.append(
                    dict(
                        **entry,
                        retrieved=retrieved,
                        duration_ms=result["duration_ms"],
                        metrics=metrics(retrieved, entry["judgments"], payload.top_k),
                    )
                )
            aggregates = {}
            for name in items[0]["metrics"]:
                values = [
                    item["metrics"][name]
                    for item in items
                    if item["metrics"][name] is not None
                ]
                aggregates[name] = mean(values) if values else None
            durations = [item["duration_ms"] for item in items]
            report["runs"].append(
                {
                    "method": method,
                    "metrics": aggregates,
                    "queries": items,
                    "average_ms": mean(durations),
                    "median_ms": median(durations),
                    "p95_ms": quantiles(durations, n=100, method="inclusive")[94]
                    if len(durations) >= 20
                    else None,
                }
            )
        with engine.begin() as connection:
            item_id = connection.execute(
                insert(evaluations).values(
                    created_at=now(),
                    report=report,
                )
            ).inserted_primary_key[0]
            return get(connection, evaluations, item_id)

    return api


app = create_app()
