"""Pure-Python TF-IDF vectoriser and cosine similarity.

Implemented with the standard library only (no scikit-learn / numpy needed),
so the project and its tests run anywhere Python 3.10+ runs. The maths mirrors
the usual formulation:

    idf(term) = ln((1 + n_docs) / (1 + df(term))) + 1     (smoothed)
    tfidf     = term_count * idf,  then L2-normalised

Vectors are sparse ``dict[str, float]`` mappings.
"""

from __future__ import annotations

import math
from collections import Counter

from .text import tokenize

Vector = dict[str, float]


class TfidfVectorizer:
    """Fit TF-IDF on a list of documents (here: sentences) and transform text."""

    def __init__(self) -> None:
        self.idf_: dict[str, float] = {}
        self.vocabulary_: set[str] = set()

    def fit(self, documents: list[str]) -> "TfidfVectorizer":
        if not documents:
            raise ValueError("cannot fit TF-IDF on an empty document list")
        doc_freq: Counter[str] = Counter()
        for doc in documents:
            for term in set(tokenize(doc)):
                doc_freq[term] += 1
        n_docs = len(documents)
        self.idf_ = {
            term: math.log((1 + n_docs) / (1 + df)) + 1.0
            for term, df in doc_freq.items()
        }
        self.vocabulary_ = set(self.idf_)
        return self

    def transform_one(self, text: str) -> Vector:
        """Vectorise one piece of text. Terms unseen during fit are ignored,
        which is exactly what makes out-of-notes questions score zero."""
        counts = Counter(t for t in tokenize(text) if t in self.idf_)
        vector = {term: count * self.idf_[term] for term, count in counts.items()}
        return _l2_normalize(vector)

    def fit_transform(self, documents: list[str]) -> list[Vector]:
        self.fit(documents)
        return [self.transform_one(doc) for doc in documents]


def _l2_normalize(vector: Vector) -> Vector:
    norm = math.sqrt(sum(v * v for v in vector.values()))
    if norm == 0.0:
        return {}
    return {term: value / norm for term, value in vector.items()}


def cosine_similarity(a: Vector, b: Vector) -> float:
    """Cosine similarity of two sparse vectors, in [0, 1] for TF-IDF input."""
    if not a or not b:
        return 0.0
    # Iterate over the smaller vector.
    if len(a) > len(b):
        a, b = b, a
    dot = sum(value * b.get(term, 0.0) for term, value in a.items())
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))
