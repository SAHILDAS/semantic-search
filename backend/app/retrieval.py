"""Small-corpus ranking primitives shared by the API and experiments."""

import math
import re
from collections import Counter

import numpy as np

TOKEN = re.compile(r"\w+(?:[-.]\w+)*")


def tokens(text):
    return TOKEN.findall(text.casefold())


def similarity(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.ndim != 1 or a.shape != b.shape or not a.size:
        raise ValueError("Vectors must have the same nonzero dimension")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Vectors must contain finite values")
    dot = float(a @ b)
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return {
        "cosine": float(np.clip(dot / denominator, -1, 1)) if denominator else None,
        "dot": dot,
        "euclidean": float(np.linalg.norm(a - b)),
        "manhattan": float(np.abs(a - b).sum()),
    }


def lexical(query, passages, method):
    terms = set(tokens(query))
    corpus = [tokens(text) for text in passages]
    counts = [Counter(words) for words in corpus]
    if method == "keyword":
        return [float(len(terms & entry.keys())) for entry in counts]
    if method == "tfidf":
        from sklearn.feature_extraction.text import TfidfVectorizer

        if not any(corpus):
            return [0.0] * len(passages)
        index = TfidfVectorizer(analyzer=tokens)
        matrix = index.fit_transform(passages)
        return (matrix @ index.transform([query]).T).toarray().ravel().tolist()

    if not corpus:
        return []
    length = sum(map(len, corpus)) / len(corpus) or 1
    frequencies = {term: sum(term in entry for entry in counts) for term in terms}
    inverse = {
        term: math.log1p((len(corpus) - count + 0.5) / (count + 0.5))
        for term, count in frequencies.items()
    }
    return [
        sum(
            inverse[term]
            * entry[term]
            * 2.5
            / (entry[term] + 1.5 * (0.25 + 0.75 * len(words) / length))
            for term in terms
        )
        for words, entry in zip(corpus, counts, strict=True)
    ]


def ranked(scores, ids, minimum, limit):
    indices = [i for i, score in enumerate(scores) if score >= minimum]
    return sorted(indices, key=lambda i: (-scores[i], ids[i]))[:limit]


def fuse(lists, ids, constant=60):
    ranks = [{index: rank for rank, index in enumerate(items, 1)} for items in lists]
    scores = {
        i: sum(1 / (constant + entry[i]) for entry in ranks if i in entry)
        for i in set().union(*ranks)
    }
    order = sorted(scores, key=lambda i: (-scores[i], ids[i]))
    return order, scores, ranks


def metrics(retrieved, judgments, k):
    unique = list(dict.fromkeys(retrieved))[:k]
    gains = [judgments.get(item, 0) for item in unique]
    relevant = sum(value > 0 for value in judgments.values())
    hits = sum(value > 0 for value in gains)
    first = next((i for i, value in enumerate(gains, 1) if value > 0), None)

    def dcg(values):
        return sum((2**value - 1) / math.log2(i + 2) for i, value in enumerate(values))

    ideal = dcg(sorted(judgments.values(), reverse=True)[:k])
    return {
        "precision": hits / k,
        "recall": hits / relevant if relevant else None,
        "hit_rate": float(bool(hits)),
        "mrr": 1 / first if first else 0.0,
        "ndcg": dcg(gains) / ideal if ideal else None,
    }
