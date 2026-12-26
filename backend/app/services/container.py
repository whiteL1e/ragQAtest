"""Dependency container used by the FastAPI app and tests."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import text
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.core.config import settings as default_settings
from app.core.logging import log_event
from app.db.database import init_db
from app.rag.bm25_index import BM25Encoder
from app.rag.embeddings import EmbeddingService
from app.rag.exact_match import ExactMatchIndex
from app.rag.generator import GroundedGenerator
from app.rag.indexer import IndexPipeline
from app.rag.query_rewriter import QueryRewriter
from app.rag.reranker import Reranker
from app.rag.retriever import Retriever
from app.rag.vector_store import QdrantStore
from app.services.chat_service import ChatService
from app.services.document_service import DocumentService
from app.services.session_service import SessionService


@dataclass
class ServiceContainer:
    config: Settings
    session_factory: sessionmaker[Session]
    embedder: EmbeddingService | None
    store: QdrantStore | None
    bm25: BM25Encoder | None
    exact: ExactMatchIndex | None
    reranker: Reranker | None
    llm: Any
    rewriter: QueryRewriter
    retriever: Retriever
    generator: GroundedGenerator
    indexer: IndexPipeline
    documents: DocumentService
    sessions: SessionService
    chats: ChatService
    warnings: list[str]

    def health_checks(self) -> dict[str, bool]:
        db_ok = True
        try:
            with self.session_factory() as session:
                session.execute(text("SELECT 1"))
        except Exception:
            db_ok = False
        checks = {
            "db": db_ok,
            "qdrant": bool(self.store is not None and self.store.ping()),
            "embedding": self.embedder is not None,
            "reranker": self.reranker is not None,
            "llm": bool(self.llm is not None and getattr(self.llm, "available", False)),
        }
        return checks

    def health_status(self, checks: dict[str, bool] | None = None) -> str:
        resolved = self.health_checks() if checks is None else checks
        return "ok" if all(resolved.values()) else "degraded"

    def warmup_async(self) -> None:
        if not self.config.model_warmup:
            return

        def _warm() -> None:
            try:
                if self.embedder is not None:
                    self.embedder.warmup()
                if self.reranker is not None:
                    self.reranker.warmup()
                log_event("model_warmup_complete")
            except Exception as exc:  # pragma: no cover - network/model dependent
                log_event("model_warmup_failed", error=str(exc))

        threading.Thread(target=_warm, name="model-warmup", daemon=True).start()


def _exact_loader(factory: sessionmaker[Session]):
    from sqlalchemy import select

    from app.db.models import Chunk

    def load() -> list[Chunk]:
        with factory() as session:
            return list(session.scalars(select(Chunk)))

    return load


def build_services(
    config: Settings | None = None,
    *,
    embedder: EmbeddingService | None = None,
    store: QdrantStore | None = None,
    bm25: BM25Encoder | None = None,
    exact: ExactMatchIndex | None = None,
    reranker: Reranker | None = None,
    llm: Any = None,
    sqlite_path: str | Path | None = None,
    upload_dir: str | Path | None = None,
    init_index: bool = True,
) -> ServiceContainer:
    config = config or default_settings
    factory = sessionmaker(
        bind=init_db(str(sqlite_path) if sqlite_path else config.sqlite_path),
        expire_on_commit=False,
        class_=Session,
    )
    warnings: list[str] = []

    if exact is None:
        exact = ExactMatchIndex(loader=_exact_loader(factory))

    if embedder is None:
        embedder = EmbeddingService(
            config.embedding_model,
            config.embedding_device,
            dim=config.embedding_dim,
            batch_size=config.embedding_batch_size,
            hf_endpoint=config.hf_endpoint,
        )
    if bm25 is None:
        bm25 = BM25Encoder()
    if reranker is None:
        reranker = Reranker(
            config.reranker_model,
            config.reranker_device,
            hf_endpoint=config.hf_endpoint,
        )
    if llm is None:
        from app.llm.client import LLMClient

        llm = LLMClient(
            config.llm_base_url,
            config.llm_api_key,
            config.llm_model,
            mode=config.llm_mode,
        )

    store_available = True
    if store is None and init_index:
        try:
            store = QdrantStore(
                config.qdrant_url,
                config.qdrant_api_key,
                config.qdrant_collection,
                dim=config.embedding_dim,
            )
            store.ensure_collection()
        except Exception as exc:
            store_available = False
            store = None
            warnings.append(f"Qdrant unavailable: {exc}")
            log_event("qdrant_unavailable", error=str(exc))
    elif store is not None and init_index:
        try:
            store.ensure_collection()
        except Exception as exc:
            store_available = False
            warnings.append(f"Qdrant ensure_collection failed: {exc}")

    rewriter = QueryRewriter(llm)
    retriever = Retriever(
        embedder=embedder,
        store=store,
        bm25=bm25,
        exact=exact,
        reranker=reranker,
        rewriter=rewriter,
        fusion_top_k=config.fusion_top_k,
        final_top_k=config.final_top_k,
        dense_top_k=config.retrieval_dense_top_k,
        sparse_top_k=config.retrieval_sparse_top_k,
        exact_top_k=config.retrieval_exact_top_k,
    )
    generator = GroundedGenerator(
        llm,
        score_threshold=config.rerank_score_threshold,
        llm_mode=config.llm_mode,
    )
    indexer = IndexPipeline(factory, embedder=embedder, store=store, bm25=bm25, exact=exact)
    documents = DocumentService(factory, indexer, upload_dir=upload_dir or config.upload_dir)
    sessions = SessionService(factory)
    chats = ChatService(factory, retriever, generator, sessions)
    if exact is not None:
        exact.refresh()
    if not store_available:
        log_event("degraded_startup", warnings=warnings)
    return ServiceContainer(
        config=config,
        session_factory=factory,
        embedder=embedder,
        store=store,
        bm25=bm25,
        exact=exact,
        reranker=reranker,
        llm=llm,
        rewriter=rewriter,
        retriever=retriever,
        generator=generator,
        indexer=indexer,
        documents=documents,
        sessions=sessions,
        chats=chats,
        warnings=warnings,
    )
