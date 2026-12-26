"""Cross-encoder reranking for retrieved candidates."""

from __future__ import annotations

import math
import os
import threading
from typing import Any

from app.core.config import settings
from app.rag.types import ScoredChunk


def _sigmoid(score: float) -> float:
    if score >= 0.0:
        exp_neg = math.exp(-score)
        return 1.0 / (1.0 + exp_neg)
    exp_pos = math.exp(score)
    return exp_pos / (1.0 + exp_pos)


class Reranker:
    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        *,
        max_length: int = 512,
        batch_size: int = 16,
        model: Any = None,
        hf_endpoint: str | None = None,
    ) -> None:
        self.model_name = model_name or settings.reranker_model
        self.device = device or settings.reranker_device
        self.max_length = max_length
        self.batch_size = batch_size
        self.hf_endpoint = hf_endpoint or settings.hf_endpoint
        self._model = model
        self._lock = threading.Lock()

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            if self.hf_endpoint:
                os.environ.setdefault("HF_ENDPOINT", self.hf_endpoint)
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(
                self.model_name,
                device=self.device,
                max_length=self.max_length,
            )
            return self._model

    def warmup(self) -> None:
        model = self._ensure_model()
        model.predict([["预热", "预热"]], batch_size=1)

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
            score = _sigmoid(float(raw))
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
