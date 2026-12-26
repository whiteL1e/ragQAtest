"""Document management service (upload, list, delete, reindex)."""

from __future__ import annotations

import uuid
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import settings
from app.core.exceptions import (
    IndexErrorApp,
    NotFoundError,
    UnsupportedFileError,
)
from app.core.logging import log_event
from app.db.models import Chunk, Document
from app.db.repositories import DocumentRepository
from app.ingest.loaders import SUPPORTED_EXTENSIONS
from app.ingest.pipeline import IngestionPipeline, IngestReport
from app.rag.indexer import IndexPipeline

MAX_UPLOAD_BYTES = 20 * 1024 * 1024


class DocumentService:
    def __init__(
        self,
        session_factory: sessionmaker[Session],
        indexer: IndexPipeline,
        *,
        upload_dir: str | Path | None = None,
    ) -> None:
        self.session_factory = session_factory
        self.indexer = indexer
        self.upload_dir = Path(upload_dir or settings.upload_dir)

    def upload(
        self, filename: str, data: bytes, *, replace_doc_id: str | None = None
    ) -> IngestReport:
        suffix = Path(filename).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise UnsupportedFileError(f"Unsupported file type: {suffix or 'unknown'}")
        if len(data) > MAX_UPLOAD_BYTES:
            raise UnsupportedFileError("File exceeds the 20MB limit")
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        target = self.upload_dir / f"{uuid.uuid4().hex}{suffix}"
        target.write_bytes(data)
        try:
            with self.session_factory() as session:
                report = IngestionPipeline(session).ingest_file(
                    target, filename=filename, replace_doc_id=replace_doc_id
                )
            if report.status != "indexed" or not report.doc_id:
                target.unlink(missing_ok=True)
                return report
            if replace_doc_id and replace_doc_id != report.doc_id:
                try:
                    self.indexer.delete_document(replace_doc_id)
                except IndexErrorApp:
                    log_event("replace_old_vector_cleanup_failed", doc_id=replace_doc_id)
            try:
                self.indexer.index_document(report.doc_id)
            except IndexErrorApp as exc:
                self._mark_failed(report.doc_id, str(exc))
                report.status = "failed"
                report.error = str(exc)
            return report
        except Exception:
            target.unlink(missing_ok=True)
            raise

    def list_documents(self) -> list[Document]:
        with self.session_factory() as session:
            return list(session.scalars(select(Document).order_by(Document.created_at.desc())))

    def get(self, doc_id: str) -> Document:
        with self.session_factory() as session:
            doc = DocumentRepository(session).get(doc_id)
            if doc is None:
                raise NotFoundError(f"Document not found: {doc_id}")
            session.expunge(doc)
            return doc

    def delete(self, doc_id: str) -> None:
        source_path: str | None = None
        with self.session_factory() as session:
            repo = DocumentRepository(session)
            doc = repo.get(doc_id)
            if doc is None:
                raise NotFoundError(f"Document not found: {doc_id}")
            source_path = doc.source_path
        self.indexer.delete_document(doc_id)
        with self.session_factory() as session:
            repo = DocumentRepository(session)
            doc = repo.get(doc_id)
            if doc is None:
                raise NotFoundError(f"Document not found: {doc_id}")
            repo.delete(doc)
            session.commit()
        if source_path:
            path = Path(source_path)
            try:
                if path.resolve().is_relative_to(self.upload_dir.resolve()):
                    path.unlink(missing_ok=True)
            except OSError:
                log_event("upload_cleanup_failed", doc_id=doc_id, path=source_path)
        self.indexer.refresh_exact()
        log_event("document_deleted", doc_id=doc_id)

    def reindex(self, doc_id: str) -> dict[str, str | int]:
        with self.session_factory() as session:
            if DocumentRepository(session).get(doc_id) is None:
                raise NotFoundError(f"Document not found: {doc_id}")
        written = self.indexer.reindex_doc(doc_id)
        return {"doc_id": doc_id, "points": written}

    def chunk_count(self, doc_id: str) -> int:
        from sqlalchemy import func

        with self.session_factory() as session:
            return int(
                session.scalar(
                    select(func.count()).select_from(Chunk).where(Chunk.doc_id == doc_id)
                )
                or 0
            )

    def _mark_failed(self, doc_id: str, error: str) -> None:
        with self.session_factory() as session:
            doc = DocumentRepository(session).get(doc_id)
            if doc is None:
                return
            doc.status = "failed"
            doc.error = error
            session.commit()
