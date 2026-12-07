"""Lexical retriever (TF-IDF on accent-stripped text, word + character n-grams).

Chosen for the MVP because it runs offline with no model download and handles Vietnamese typed with or
without accents. An embedding retriever (bge-m3 + Chroma) can replace it behind the same interface.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer

from advisory.kb import Chunk
from advisory.text import normalize


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class TfidfRetriever:
    def __init__(self, chunks: list[Chunk], disease_boost: float = 0.15) -> None:
        self.chunks = chunks
        self.disease_boost = disease_boost
        corpus = [normalize(f"{c.title} {c.section} {c.text}") for c in chunks]
        self.word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(corpus)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True).fit(corpus)
        self.matrix = self._encode(corpus)

    def _encode(self, texts: list[str]):  # noqa: ANN202
        m = hstack([self.word.transform(texts), self.char.transform(texts)]).tocsr()
        norms = np.sqrt(m.multiply(m).sum(axis=1)).A1
        norms[norms == 0] = 1.0
        return m.multiply(1 / norms[:, None]).tocsr()

    def search(self, query: str, k: int = 4, disease: str | None = None, min_score: float = 0.0) -> list[Hit]:
        q = self._encode([normalize(query)])
        scores = (self.matrix @ q.T).toarray().ravel()
        if disease:
            scores = scores + np.array(
                [self.disease_boost if c.disease == disease else 0.0 for c in self.chunks]
            )
        order = np.argsort(-scores)[:k]
        return [Hit(self.chunks[i], float(scores[i])) for i in order if scores[i] >= min_score]
