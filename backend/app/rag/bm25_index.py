"""Sparse BM25-style encoder: jieba terms + stable hashed indices.

fastembed's ``Qdrant/bm25`` is used when available; a deterministic jieba
term-frequency encoder is the offline fallback. Qdrant applies IDF through
``Modifier.IDF`` on the collection, so this module only produces term counts.
"""

from __future__ import annotations

import hashlib
import threading
from typing import Any

import jieba
from qdrant_client import models

_MAX_INDEX = 2**31 - 1


def tokenize(text: str) -> list[str]:
    tokens = [token.strip().lower() for token in jieba.cut(text)]
    return [token for token in tokens if token and not token.isspace()]


def _token_index(token: str) -> int:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "big") % _MAX_INDEX


class BM25Encoder:
    def __init__(self, *, backend: str = "auto", model_name: str = "Qdrant/bm25") -> None:
        self.backend = backend
        self.model_name = model_name
        self._model: Any = None
        self._lock = threading.Lock()
        self._resolved: str | None = None

    def _sparse_model(self) -> Any:
        if self._resolved == "jieba":
            return None
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            if self.backend == "jieba":
                self._resolved = "jieba"
                return None
            try:
                from fastembed import SparseTextEmbedding

                self._model = SparseTextEmbedding(model_name=self.model_name)
                self._resolved = "fastembed"
            except Exception:
                self._resolved = "jieba"
                self._model = None
            return self._model

    def _encode_jieba(self, text: str) -> models.SparseVector:
        counts: dict[int, float] = {}
        for token in tokenize(text):
            index = _token_index(token)
            counts[index] = counts.get(index, 0.0) + 1.0
        if not counts:
            return models.SparseVector(indices=[], values=[])
        items = sorted(counts.items())
        return models.SparseVector(
            indices=[index for index, _ in items],
            values=[value for _, value in items],
        )

    def _encode(self, text: str) -> models.SparseVector:
        if not text.strip():
            return models.SparseVector(indices=[], values=[])
        model = self._sparse_model()
        if model is None:
            return self._encode_jieba(text)
        prepared = " ".join(tokenize(text))
        embedding = next(iter(model.embed([prepared])))
        return models.SparseVector(indices=list(embedding.indices), values=list(embedding.values))

    def embed_documents(self, texts: list[str]) -> list[models.SparseVector]:
        return [self._encode(text) for text in texts]

    def embed_query(self, text: str) -> models.SparseVector:
        return self._encode(text)
