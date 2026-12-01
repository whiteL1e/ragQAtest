"""Cross-encoder reranking for retrieved candidates."""

from __future__ import annotations

import math
import threading
from typing import Any

from app.core.config import settings
from app.rag.types import ScoredChunk


class Reranker:
    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        *,
        max_length: int = 512,
        batch_size: int = 16,
        model: Any = None,
    ) -> None:
        self.model_name = model_name or settings.reranker_model
        self.device = device or settings.reranker_device
        self.max_length = max_length
        self.batch_size = batch_size
        self._model = model
        self._lock = threading.Lock()

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(
                self.model_name,
                device=self.device,
                max_length=self.max_length,
            )
            return self._model

    def rerank(
        self, query: str, candidates: list[ScoredChunk], top_k: int | None = None
    ) -> list[ScoredChunk]:
        if not candidates:
            return []
        model = self._ensure_model()
        pairs = [[query, item.text] for item in candidates]
        raw_scores = model.predict(pairs, batch_size=self.batch_size)
        scored: list[ScoredChunk] = []
        for item, raw in zip(candidates, raw_scores, strict=True):
            score = float(raw)
            if not 0.0 <= score <= 1.0:
                score = 1.0 / (1.0 + math.exp(-score))
            clone = ScoredChunk(
                chunk_id=item.chunk_id,
                doc_id=item.doc_id,
                source_file=item.source_file,
                text=item.text,
                score=round(score, 6),
                page_no=item.page_no,
                line_start=item.line_start,
                line_end=item.line_end,
                heading_path=item.heading_path,
                chunk_index=item.chunk_index,
                channels=dict(item.channels),
            )
            scored.append(clone)
        scored.sort(key=lambda item: (-item.score, item.chunk_id))
        return scored[:top_k] if top_k is not None else scored
