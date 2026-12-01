"""Retrieval orchestrator: rewrite → route → recall → RRF → rerank."""

from __future__ import annotations

import time

from app.core.config import settings
from app.core.exceptions import RetrievalError
from app.core.logging import log_event
from app.rag.bm25_index import BM25Encoder
from app.rag.embeddings import EmbeddingService
from app.rag.exact_match import ExactMatchIndex
from app.rag.fusion import merge_ranked, rrf_fuse
from app.rag.query_rewriter import QueryRewriter
from app.rag.reranker import Reranker
from app.rag.router import QueryRouter
from app.rag.types import RetrievalResult, ScoredChunk
from app.rag.vector_store import QdrantStore


class Retriever:
    def __init__(
        self,
        *,
        embedder: EmbeddingService | None,
        store: QdrantStore | None,
        bm25: BM25Encoder | None,
        exact: ExactMatchIndex | None,
        reranker: Reranker | None,
        rewriter: QueryRewriter | None = None,
        router: QueryRouter | None = None,
        fusion_top_k: int | None = None,
        final_top_k: int | None = None,
        dense_top_k: int | None = None,
        sparse_top_k: int | None = None,
        exact_top_k: int | None = None,
    ) -> None:
        self.embedder = embedder
        self.store = store
        self.bm25 = bm25
        self.exact = exact
        self.reranker = reranker
        self.rewriter = rewriter or QueryRewriter()
        self.router = router or QueryRouter()
        self.fusion_top_k = fusion_top_k or settings.fusion_top_k
        self.final_top_k = final_top_k or settings.final_top_k
        self.dense_top_k = dense_top_k or settings.retrieval_dense_top_k
        self.sparse_top_k = sparse_top_k or settings.retrieval_sparse_top_k
        self.exact_top_k = exact_top_k or settings.retrieval_exact_top_k

    async def retrieve(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
        top_k: int | None = None,
    ) -> RetrievalResult:
        started = time.perf_counter()
        timings: dict[str, float] = {}
        rewrite_started = time.perf_counter()
        rewrite = await self.rewriter.rewrite(question, history)
        plan = self.router.route(rewrite.query_type)
        timings["rewrite_ms"] = round((time.perf_counter() - rewrite_started) * 1000, 2)
        if not plan.retrieve:
            return RetrievalResult(
                candidates=[],
                selected=[],
                rewritten_query=rewrite.rewritten_query,
                query_type=plan.query_type,
                timings_ms=timings,
            )

        queries = [rewrite.rewritten_query]
        if plan.use_sub_queries:
            queries.extend(rewrite.sub_queries)

        recall_started = time.perf_counter()
        dense_lists: list[list[ScoredChunk]] = []
        sparse_lists: list[list[ScoredChunk]] = []
        exact_lists: list[list[ScoredChunk]] = []
        try:
            for query in queries:
                if self.embedder is not None and self.store is not None:
                    vector = self.embedder.encode_query(query)
                    if vector:
                        dense_lists.append(self.store.search_dense(vector, self.dense_top_k))
                if self.bm25 is not None and self.store is not None:
                    sparse = self.bm25.embed_query(query)
                    if sparse.indices:
                        sparse_lists.append(
                            self.store.search_sparse(
                                list(sparse.indices), list(sparse.values), self.sparse_top_k
                            )
                        )
                if self.exact is not None:
                    exact_lists.append(self.exact.search(query, self.exact_top_k))
        except Exception as exc:
            log_event("retrieval_recall_error", error=str(exc))
            raise RetrievalError(f"Retrieval failed: {exc}") from exc
        timings["recall_ms"] = round((time.perf_counter() - recall_started) * 1000, 2)

        channel_results = {
            "dense": merge_ranked(dense_lists),
            "sparse": merge_ranked(sparse_lists),
            "exact": merge_ranked(exact_lists),
        }
        fusion_started = time.perf_counter()
        fused = rrf_fuse(
            channel_results,
            plan.channel_weights,
            limit=self.fusion_top_k,
        )
        timings["fusion_ms"] = round((time.perf_counter() - fusion_started) * 1000, 2)

        rerank_started = time.perf_counter()
        if self.reranker is not None:
            candidates = self.reranker.rerank(rewrite.rewritten_query, fused, self.fusion_top_k)
        else:
            candidates = fused
        timings["rerank_ms"] = round((time.perf_counter() - rerank_started) * 1000, 2)

        limit = top_k or self.final_top_k
        selected = candidates[:limit]
        timings["total_ms"] = round((time.perf_counter() - started) * 1000, 2)
        log_event(
            "retrieval_complete",
            query_type=plan.query_type,
            candidates=len(candidates),
            selected=len(selected),
            total_ms=timings["total_ms"],
        )
        return RetrievalResult(
            candidates=candidates,
            selected=selected,
            rewritten_query=rewrite.rewritten_query,
            query_type=plan.query_type,
            timings_ms=timings,
        )
