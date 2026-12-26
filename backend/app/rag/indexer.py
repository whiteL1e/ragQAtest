"""Document indexing pipeline: encode chunks and write/delete Qdrant points."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.core.exceptions import IndexErrorApp
from app.core.logging import log_event
from app.db.models import Chunk
from app.db.repositories import ChunkRepository, DocumentRepository
from app.rag.bm25_index import BM25Encoder
from app.rag.embeddings import EmbeddingService
from app.rag.exact_match import ExactMatchIndex
from app.rag.vector_store import QdrantStore


class IndexPipeline:
    def __init__(
        self,
        session_factory: sessionmaker[Session],
        *,
        embedder: EmbeddingService | None,
        store: QdrantStore | None,
        bm25: BM25Encoder | None,
        exact: ExactMatchIndex | None,
    ) -> None:
        self.session_factory = session_factory
        self.embedder = embedder
        self.store = store
        self.bm25 = bm25
        self.exact = exact

    def index_document(self, doc_id: str) -> int:
        if self.store is None or self.embedder is None or self.bm25 is None:
            self._refresh_exact()
            raise IndexErrorApp("Vector index is not available")
        with self.session_factory() as session:
            doc = DocumentRepository(session).get(doc_id)
            if doc is None:
                raise IndexErrorApp(f"Document not found: {doc_id}")
            chunks = ChunkRepository(session).list_by_doc(doc_id)
            if not chunks:
                return 0
            texts = [chunk.text for chunk in chunks]
            try:
                dense = self.embedder.encode_documents(texts)
                sparse = self.bm25.embed_documents(texts)
                written = self.store.upsert_chunks(chunks, dense, sparse)
            except Exception as exc:
                doc.status = "failed"
                doc.error = str(exc)
                session.commit()
                log_event("index_failed", doc_id=doc_id, error=str(exc))
                raise IndexErrorApp(f"Indexing failed: {exc}") from exc
            doc.chunk_count = len(chunks)
            doc.status = "indexed"
            doc.error = None
            session.commit()
        self._refresh_exact()
        log_event("index_complete", doc_id=doc_id, points=written)
        return written

    def reindex_doc(self, doc_id: str) -> int:
        if self.store is None or self.embedder is None or self.bm25 is None:
            self._refresh_exact()
            raise IndexErrorApp("Vector index is not available")
        with self.session_factory() as session:
            doc = DocumentRepository(session).get(doc_id)
            if doc is None:
                raise IndexErrorApp(f"Document not found: {doc_id}")
            chunks = ChunkRepository(session).list_by_doc(doc_id)
            if not chunks:
                try:
                    self.store.delete_by_doc(doc_id)
                except Exception as exc:
                    raise IndexErrorApp(f"Unable to clear old vectors: {exc}") from exc
                self._refresh_exact()
                return 0
            texts = [chunk.text for chunk in chunks]
            # Encode new vectors before deleting old points so failures keep old index intact.
            try:
                dense = self.embedder.encode_documents(texts)
                sparse = self.bm25.embed_documents(texts)
            except Exception as exc:
                log_event("reindex_encode_failed", doc_id=doc_id, error=str(exc))
                raise IndexErrorApp(f"Indexing failed: {exc}") from exc
            try:
                self.store.delete_by_doc(doc_id)
                written = self.store.upsert_chunks(chunks, dense, sparse)
            except Exception as exc:
                doc.status = "failed"
                doc.error = str(exc)
                session.commit()
                raise IndexErrorApp(f"Unable to rebuild vectors: {exc}") from exc
            doc.chunk_count = len(chunks)
            doc.status = "indexed"
            doc.error = None
            session.commit()
        self._refresh_exact()
        log_event("index_complete", doc_id=doc_id, points=written)
        return written

    def delete_document(self, doc_id: str) -> None:
        if self.store is not None:
            try:
                self.store.delete_by_doc(doc_id)
            except Exception as exc:
                raise IndexErrorApp(f"Unable to delete vectors: {exc}") from exc
        self._refresh_exact()

    def index_stats(self) -> dict[str, int]:
        with self.session_factory() as session:
            documents = DocumentRepository(session).count()
            chunks = ChunkRepository(session).count()
        points = 0
        if self.store is not None:
            try:
                points = self.store.count()
            except Exception:
                points = 0
        return {"documents": documents, "chunks": chunks, "points": points}

    def refresh_exact(self) -> None:
        self._refresh_exact()

    def _refresh_exact(self) -> None:
        if self.exact is None or self.session_factory is None:
            return

        def load() -> list[Chunk]:
            with self.session_factory() as session:
                return list(session.scalars(select(Chunk)))

        self.exact.refresh(load)
