"""End-to-end ingestion: load → clean → chunk → dedupe → persist."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.logging import log_event
from app.db.models import Chunk, Document
from app.db.repositories import ChunkRepository, DocumentRepository
from app.ingest.chunker import ChunkDraft, chunk_document
from app.ingest.cleaner import clean_text
from app.ingest.dedupe import content_hash, dedupe_chunks, sha256_bytes
from app.ingest.loaders import ParsedBlock, detect_file_type, load_document


@dataclass
class IngestReport:
    status: str
    doc_id: str | None = None
    chunk_count: int = 0
    duplicate_chunks: int = 0
    cross_doc_duplicate_chunks: int = 0
    warnings: list[str] = field(default_factory=list)
    error: str | None = None
    filename: str | None = None


class IngestionPipeline:
    def __init__(
        self,
        session: Session,
        *,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        chunk_min_size: int | None = None,
    ) -> None:
        self.session = session
        self.documents = DocumentRepository(session)
        self.chunks = ChunkRepository(session)
        self.chunk_size = settings.chunk_size if chunk_size is None else chunk_size
        self.chunk_overlap = settings.chunk_overlap if chunk_overlap is None else chunk_overlap
        self.chunk_min_size = settings.chunk_min_size if chunk_min_size is None else chunk_min_size

    def ingest_file(
        self,
        path: str | Path,
        *,
        filename: str | None = None,
        replace_doc_id: str | None = None,
    ) -> IngestReport:
        path = Path(path)
        filename = filename or path.name
        try:
            file_type = detect_file_type(filename)
            data = path.read_bytes()
        except Exception as exc:
            return IngestReport(status="failed", error=str(exc), filename=filename)

        digest = sha256_bytes(data)
        existing = self.documents.get_by_sha(digest)
        if existing is not None and existing.id != replace_doc_id:
            if existing.status == "failed":
                replace_doc_id = existing.id
            else:
                return IngestReport(
                    status="duplicate",
                    doc_id=existing.id,
                    chunk_count=existing.chunk_count,
                    filename=filename,
                    warnings=["File already ingested"],
                )

        try:
            if replace_doc_id:
                old = self.documents.get(replace_doc_id)
                if old is not None:
                    self.documents.delete(old)
                    self.session.flush()

            parsed = load_document(path)
            cleaned_blocks = self._clean_blocks(parsed.blocks)
            drafts = chunk_document(
                cleaned_blocks,
                chunk_size=self.chunk_size,
                overlap=self.chunk_overlap,
                min_size=self.chunk_min_size,
            )
            if not drafts:
                raise ValueError("Document produced no chunks")

            existing_hashes = set(self.session.scalars(select(Chunk.content_hash)))
            deduped = dedupe_chunks(drafts, existing_hashes)
            if not deduped.chunks:
                raise ValueError("Document produced no unique chunks")

            doc = Document(
                id=str(uuid.uuid4()),
                filename=filename,
                file_type=file_type,
                source_path=str(path.resolve()),
                sha256=digest,
                size_bytes=len(data),
                page_count=parsed.page_count,
                chunk_count=len(deduped.chunks),
                status="indexed",
                error=None,
            )
            self.session.add(doc)
            self.session.flush()

            chunk_rows = [self._to_model(doc, draft, digest) for draft in deduped.chunks]
            self.chunks.add_many(chunk_rows)
            self.session.commit()

            warnings: list[str] = []
            if deduped.duplicate_chunks:
                warnings.append(f"Skipped {deduped.duplicate_chunks} duplicate chunks")
            log_event(
                "ingest_complete",
                doc_id=doc.id,
                filename=filename,
                chunks=len(chunk_rows),
                duplicate_chunks=deduped.duplicate_chunks,
            )
            return IngestReport(
                status="indexed",
                doc_id=doc.id,
                chunk_count=len(chunk_rows),
                duplicate_chunks=deduped.duplicate_chunks,
                cross_doc_duplicate_chunks=deduped.cross_doc_duplicate_chunks,
                warnings=warnings,
                filename=filename,
            )
        except IntegrityError:
            self.session.rollback()
            duplicate = self.documents.get_by_sha(digest)
            return IngestReport(
                status="duplicate" if duplicate else "failed",
                doc_id=duplicate.id if duplicate else None,
                chunk_count=duplicate.chunk_count if duplicate else 0,
                filename=filename,
                error=None if duplicate else "Database integrity error",
            )
        except Exception as exc:
            self.session.rollback()
            log_event("ingest_failed", filename=filename, error=str(exc))
            return IngestReport(status="failed", error=str(exc), filename=filename)

    def _clean_blocks(self, blocks: list[ParsedBlock]) -> list[ParsedBlock]:
        cleaned: list[ParsedBlock] = []
        for block in blocks:
            text = clean_text(block.text)
            if not text.strip():
                continue
            cleaned.append(
                ParsedBlock(
                    text=text,
                    page_no=block.page_no,
                    line_start=block.line_start,
                    line_end=block.line_end,
                    heading_path=block.heading_path,
                    char_start=block.char_start,
                    char_end=block.char_start + len(text),
                    is_code=block.is_code,
                )
            )
        return cleaned

    @staticmethod
    def _to_model(doc: Document, draft: ChunkDraft, doc_sha: str) -> Chunk:
        digest = content_hash(draft.text)
        point_id = uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_sha}:{draft.chunk_index}:{digest}")
        return Chunk(
            id=str(point_id),
            doc_id=doc.id,
            chunk_index=draft.chunk_index,
            text=draft.text,
            content_hash=digest,
            source_file=doc.filename,
            page_no=draft.page_no,
            line_start=draft.line_start,
            line_end=draft.line_end,
            heading_path=draft.heading_path,
            char_start=draft.char_start,
            char_end=draft.char_end,
        )


def page_label(page_no: int | None, line_start: int | None, line_end: int | None) -> str:
    if page_no is not None:
        return f"第{page_no}页"
    if line_start is not None:
        if line_end is not None and line_end != line_start:
            return f"第{line_start}-{line_end}行"
        return f"第{line_start}行"
    return "未知位置"
