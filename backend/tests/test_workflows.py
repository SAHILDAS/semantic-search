import os

import numpy as np
import pytest
from backend.app.ingest import chunk, extract
from backend.app.main import create_app
from backend.app.retrieval import fuse, metrics, similarity
from fastapi.testclient import TestClient


class FixtureEncoder:
    dimension = 4
    fingerprint = "deterministic-fixture-v1"

    def token_count(self, text):
        return len(text.split()) + 2

    def encode(self, texts):
        vectors = []
        for text in texts:
            if "docker" in text.lower() or "container" in text.lower():
                vector = [1, 0, 0, 0]
            else:
                vector = [0, 1, 0, 0]
            vectors.append(vector)
        return np.asarray(vectors, dtype=np.float32)


def test_math_and_chunk_overlap():
    with pytest.raises(ValueError):
        similarity([1, 2], [1])
    assert similarity([0, 0], [1, 0])["cosine"] is None
    assert similarity([1, 0], [2, 0]) == {
        "cosine": 1,
        "dot": 2,
        "euclidean": 1,
        "manhattan": 1,
    }
    assert fuse([[0, 1], [1, 0]], ["z", "a"])[0] == [1, 0]
    assert metrics(["b", "b", "a"], {"a": 2}, 3)["precision"] == pytest.approx(1 / 3)
    assert metrics([], {}, 5)["recall"] is None
    text = "zero one two three four five"
    pieces = chunk([(2, text)], FixtureEncoder().token_count, size=4, overlap=2)
    assert [piece["content"] for piece in pieces] == [
        "zero one two three",
        "two three four five",
    ]
    assert all(text[p["char_start"] : p["char_end"]] == p["content"] for p in pieces)


def test_text_pdf_and_request_origin(tmp_path):
    import pymupdf

    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((72, 72), "A searchable PDF passage.")
        data = pdf.tobytes()
    pages, length = extract("source.pdf", data)
    assert pages[0][0] == 1 and "searchable PDF" in pages[0][1]
    assert length > 0
    with TestClient(
        create_app(tmp_path / "origin.sqlite3", FixtureEncoder())
    ) as client:
        response = client.post(
            "/api/v1/collections",
            json={"name": "Cross-origin"},
            headers={"Origin": "https://example.org"},
        )
        assert response.status_code == 403


def workflow(tmp_path, encoder):
    database = tmp_path / "test.sqlite3"
    with TestClient(create_app(database, encoder)) as client:
        first = client.post("/api/v1/collections", json={"name": "Engineering"}).json()[
            "id"
        ]
        second = client.post("/api/v1/collections", json={"name": "Other"}).json()["id"]
        assert len(client.get("/api/v1/collections").json()) == 2
        upload_path = f"/api/v1/collections/{first}/documents"
        upload = (
            "containers.txt",
            b"Docker containers package an application and its dependencies.",
        )
        response = client.post(upload_path, files={"file": upload})
        assert response.status_code == 201, response.text
        document = response.json()["id"]
        assert client.post(upload_path, files={"file": upload}).status_code == 409
        assert (
            client.post(upload_path, files={"file": ("empty.md", b"  ")}).status_code
            == 422
        )
        assert (
            client.post(
                upload_path, files={"file": ("broken.pdf", b"bad PDF")}
            ).status_code
            == 422
        )
        assert (
            client.post(
                upload_path, files={"file": ("wrong.exe", b"refused")}
            ).status_code
            == 422
        )
        assert (
            client.post(
                f"/api/v1/collections/{second}/documents", files={"file": upload}
            ).status_code
            == 201
        )
        search = {"collection_id": first, "query": "docker containers", "top_k": 3}
        result = client.post(
            "/api/v1/search/compare",
            json={
                **search,
                "methods": ["keyword", "tfidf", "bm25", "semantic", "numpy", "hybrid"],
            },
        )
        assert result.status_code == 200, result.text
        runs = result.json()["runs"]
        assert all(
            [hit["document_id"] for hit in run["results"]] == [document] for run in runs
        )
        assert runs[3]["results"][0]["score"] == pytest.approx(
            runs[4]["results"][0]["score"], abs=1e-6
        )
        assert runs[-1]["results"][0]["lexical_rank"] == 1
        assert client.get(f"/api/v1/collections/{first}/index").json()["vectors"] == 1
        assert client.delete(f"/api/v1/documents/{document}").status_code == 204
        assert client.post("/api/v1/search", json=search).json()["results"] == []
        assert (
            client.post(f"/api/v1/collections/{first}/index/rebuild").json()["vectors"]
            == 0
        )
        assert (
            client.post(
                "/api/v1/embeddings/compare",
                json={"first": "docker", "second": "containers"},
            ).status_code
            == 200
        )
    with TestClient(create_app(database, encoder)) as client:
        remaining = client.post(
            "/api/v1/search", json={**search, "collection_id": second}
        )
        assert len(remaining.json()["results"]) == 1
        assert client.post("/api/v1/search", json=search).json()["results"] == []


def test_fixture_workflow(tmp_path):
    workflow(tmp_path, FixtureEncoder())


def test_evaluation_fixture(tmp_path):
    with TestClient(
        create_app(tmp_path / "evaluation.sqlite3", FixtureEncoder())
    ) as client:
        response = client.post(
            "/api/v1/evaluations/run",
            json={"methods": ["bm25", "semantic", "hybrid"], "top_k": 5},
        )
        assert response.status_code == 200, response.text
        result = response.json()
        assert all(len(run["queries"]) == 20 for run in result["report"]["runs"])
        assert client.get(f"/api/v1/evaluations/{result['id']}").json() == result


@pytest.mark.skipif(
    os.getenv("SEMANTIC_REAL_MODEL") != "1", reason="opt-in HF model cache"
)
def test_real_model_workflow(tmp_path):
    from backend.app.embedding import Encoder

    workflow(tmp_path, Encoder())
