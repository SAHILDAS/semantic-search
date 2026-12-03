"""Run from the repository root with python -m experiments.fundamentals."""

from collections import Counter
from math import log, sqrt

import numpy as np

from backend.app.retrieval import fuse, lexical, metrics, similarity, tokens


def tfidf(corpus, query):
    counts = [Counter(tokens(doc)) for doc in corpus]
    vocabulary = sorted(set().union(*counts))
    idf = [
        1 + log((1 + len(corpus)) / (1 + sum(term in doc for doc in counts)))
        for term in vocabulary
    ]

    def vector(count):
        values = [
            count[term] * weight for term, weight in zip(vocabulary, idf, strict=True)
        ]
        length = sqrt(sum(value**2 for value in values)) or 1
        return [value / length for value in values]

    q = vector(Counter(tokens(query)))
    return [sum(a * b for a, b in zip(vector(doc), q, strict=True)) for doc in counts]


def main():
    a, b = np.array([1, 2, 2]), np.array([2, 0, 0])
    assert np.array_equal(a + b, [3, 2, 2])
    assert np.array_equal(a - b, [-1, 2, 2])
    assert np.linalg.norm(a, 1) == 5 and np.linalg.norm(a) == 3 and a @ b == 2
    assert np.isclose(np.abs(a / 5).sum(), 1) and np.isclose(np.linalg.norm(a / 3), 1)
    for other, expected in [
        ([1, 0], 1),
        ([-1, 0], -1),
        ([0, 1], 0),
        ([2, 0], 1),
        ([0, 0], None),
    ]:
        assert similarity([1, 0], other)["cosine"] == expected
    corpus = [
        "docker containers",
        "docker image image",
        "python functions",
        "sql joins",
        "text search",
    ]
    manual = tfidf(corpus, "docker image")
    np.testing.assert_allclose(manual, lexical("docker image", corpus, "tfidf"))
    print(
        "Keyword and BM25",
        *(lexical("docker image", corpus, method) for method in ("keyword", "bm25")),
    )
    assert fuse([[0, 1], [1, 2]], ["a", "b", "c"])[0][0] == 1
    assert metrics(["b", "b", "a"], {"a": 2}, 3)["mrr"] == 0.5
    print("Vector, TF-IDF, RRF, and metric checks passed")


if __name__ == "__main__":
    main()
