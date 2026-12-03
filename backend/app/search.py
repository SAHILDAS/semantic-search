"""Versioned collection snapshots and exact retrieval."""

from collections import OrderedDict
from threading import Lock
from time import perf_counter

import numpy as np
from sqlalchemy import select

from .retrieval import fuse, lexical, ranked, tokens
from .store import chunks, documents


class Search:
    def __init__(self, encoder):
        self.encoder = encoder
        self.indexes = OrderedDict()
        self.lock = Lock()

    def snapshot(self, connection, collection, document_id=None):
        statement = (
            select(chunks, documents.c.name.label("document_name"))
            .join(documents)
            .where(documents.c.collection_id == collection["id"])
            .order_by(chunks.c.id)
        )
        if document_id is not None:
            statement = statement.where(documents.c.id == document_id)
        return [dict(row) for row in connection.execute(statement).mappings()]

    def matrix(self, rows):
        return np.stack([np.frombuffer(row["vector"], dtype="<f4") for row in rows])

    def index(self, key, rows, rebuild=False):
        with self.lock:
            if rebuild:
                self.indexes.pop(key, None)
            if key not in self.indexes:
                import faiss

                start = perf_counter()
                index = faiss.IndexFlatIP(self.encoder.dimension)
                if rows:
                    index.add(self.matrix(rows))
                self.indexes[key] = index, round((perf_counter() - start) * 1000, 3)
                if len(self.indexes) > 8:
                    self.indexes.popitem(last=False)
            self.indexes.move_to_end(key)
            return self.indexes[key]

    def run(self, collection, rows, settings, method, document_level=False):
        start = perf_counter()
        ids = [row["id"] for row in rows]
        passages = [row["content"] for row in rows]
        key = (collection["id"], collection["version"], settings.document_id)
        limit = (
            settings.candidate_k
            if method == "hybrid"
            else (len(rows) if document_level else settings.top_k)
        )
        lexical_ranks, semantic_ranks = {}, {}
        scores = []
        order = []
        if rows and method in {"keyword", "tfidf", "bm25", "hybrid"}:
            scores = lexical(
                settings.query, passages, "bm25" if method == "hybrid" else method
            )
            order = ranked(scores, ids, 1e-12, limit)
        if rows and method in {"semantic", "numpy", "hybrid"}:
            query = self.encoder.encode([settings.query])
            if method == "numpy" or settings.metric != "cosine":
                matrix = self.matrix(rows)
                if settings.metric == "euclidean":
                    dense_scores = -np.linalg.norm(matrix - query, axis=1)
                elif settings.metric == "manhattan":
                    dense_scores = -np.abs(matrix - query).sum(axis=1)
                else:
                    dense_scores = np.clip(matrix @ query[0], -1, 1)
            else:
                index, _ = self.index(key, rows)
                values, positions = index.search(query, len(rows))
                dense_scores = np.empty(len(rows), dtype=np.float32)
                dense_scores[positions[0]] = np.clip(values[0], -1, 1)
            minimum = (
                settings.min_similarity
                if settings.metric == "cosine"
                else -float("inf")
            )
            dense_order = ranked(dense_scores, ids, minimum, limit)
            if method == "hybrid":
                order, scores, (lexical_ranks, semantic_ranks) = fuse(
                    [order, dense_order],
                    ids,
                    settings.rrf_k,
                )
            else:
                order, scores = dense_order, dense_scores

        results = []
        seen_documents = set()
        query_terms = set(tokens(settings.query))
        distance = method in {"semantic", "numpy"} and settings.metric != "cosine"
        for i in order:
            row = {name: value for name, value in rows[i].items() if name != "vector"}
            if document_level and row["document_id"] in seen_documents:
                continue
            seen_documents.add(row["document_id"])
            results.append(
                dict(
                    **row,
                    rank=len(results) + 1,
                    score=float(-scores[i] if distance else scores[i]),
                    matched_terms=sorted(set(tokens(row["content"])) & query_terms),
                    lexical_rank=lexical_ranks.get(i),
                    semantic_rank=semantic_ranks.get(i),
                )
            )
            if len(results) == settings.top_k:
                break
        score_type = (
            "rrf"
            if method == "hybrid"
            else (settings.metric if method in {"semantic", "numpy"} else method)
        )
        return {
            "method": method,
            "score_type": score_type,
            "results": results,
            "corpus_version": collection["version"],
            "duration_ms": round((perf_counter() - start) * 1000, 3),
        }
