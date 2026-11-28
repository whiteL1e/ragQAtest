"""BGE-M3 embedding service with lazy model loading."""

from __future__ import annotations

import os
import threading
from typing import Any

from app.core.config import settings


class EmbeddingService:
    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        *,
        dim: int = 1024,
        batch_size: int | None = None,
        model: Any = None,
        hf_endpoint: str | None = None,
    ) -> None:
        self.model_name = model_name or settings.embedding_model
        self.device = device or settings.embedding_device
        self.dim = dim
        self.batch_size = batch_size or settings.embedding_batch_size
        self.hf_endpoint = hf_endpoint or settings.hf_endpoint
        self._model = model
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            if self.hf_endpoint:
                os.environ.setdefault("HF_ENDPOINT", self.hf_endpoint)
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(
                self.model_name,
                device=self.device,
                trust_remote_code=True,
            )
            model.max_seq_length = 512
            self._model = model
            return model

    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._ensure_model()
        vectors = model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        result = vectors.tolist() if hasattr(vectors, "tolist") else [list(v) for v in vectors]
        if len(result) != len(texts):
            raise ValueError("Embedding count mismatch")
        return result

    def encode_query(self, text: str) -> list[float]:
        vectors = self.encode_documents([text])
        return vectors[0] if vectors else []

    def warmup(self) -> None:
        self.encode_query("预热")
