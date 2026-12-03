"""Inspect MiniLM behavior and run the labeled benchmark using a temporary database."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from fastapi.testclient import TestClient

from backend.app.embedding import Encoder
from backend.app.main import create_app
from backend.app.retrieval import similarity


def main():
    encoder = Encoder()
    pairs = [
        ("How do I study Python?", "What is the best way to learn Python programming?"),
        ("How do I study Python?", "How long should I simmer vegetable soup?"),
        (
            "The backup completed successfully.",
            "The backup did not complete successfully.",
        ),
        ("Finch printer code AX-417.", "Finch printer code AX-471."),
    ]
    start = perf_counter()
    encoder.encode(["Cold-start probe"])
    cold_ms = (perf_counter() - start) * 1000
    for first, second in pairs:
        vectors = encoder.encode([first, second])
        print(f"{similarity(*vectors)['cosine']:.4f}  {first} / {second}")
    with (
        TemporaryDirectory() as directory,
        TestClient(
            create_app(Path(directory) / "evaluation.sqlite3", encoder)
        ) as client,
    ):
        response = client.post(
            "/api/v1/evaluations/run",
            json={
                "methods": [
                    "keyword",
                    "tfidf",
                    "bm25",
                    "numpy",
                    "semantic",
                    "hybrid",
                ],
                "top_k": 5,
            },
        )
        response.raise_for_status()
        result = response.json()["report"]
    result["cold_encoder_ms"] = round(cold_ms, 3)
    output = Path(".runtime/benchmark-report.json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
