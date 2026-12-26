"""Document upload, listing, deletion and reindex endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, UploadFile

from app.api.deps import get_container
from app.core.exceptions import UnsupportedFileError
from app.schemas.common import DocumentOut, IngestReportOut
from app.services.container import ServiceContainer
from app.services.document_service import MAX_UPLOAD_BYTES

router = APIRouter(prefix="/documents", tags=["documents"])


def _document_out(doc) -> DocumentOut:
    return DocumentOut(
        id=doc.id,
        filename=doc.filename,
        file_type=doc.file_type,
        chunk_count=doc.chunk_count,
        status=doc.status,
        page_count=doc.page_count,
        size_bytes=doc.size_bytes,
        created_at=doc.created_at,
    )


@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    replace_doc_id: str | None = Form(None),
    container: ServiceContainer = Depends(get_container),
) -> dict:
    chunks: list[bytes] = []
    total = 0
    while chunk := await file.read(1024 * 1024):
        total += len(chunk)
        if total > MAX_UPLOAD_BYTES:
            raise UnsupportedFileError("File exceeds the 20MB limit")
        chunks.append(chunk)
    data = b"".join(chunks)
    report = container.documents.upload(
        file.filename or "upload", data, replace_doc_id=replace_doc_id
    )
    document = None
    if report.doc_id:
        try:
            document = container.documents.get(report.doc_id)
        except Exception:
            document = None
    return {
        "document": _document_out(document).model_dump() if document else None,
        "report": IngestReportOut(
            status=report.status,
            doc_id=report.doc_id,
            chunk_count=report.chunk_count,
            duplicate_chunks=report.duplicate_chunks,
            cross_doc_duplicate_chunks=report.cross_doc_duplicate_chunks,
            warnings=report.warnings,
            error=report.error,
        ).model_dump(),
    }


@router.get("", response_model=list[DocumentOut])
def list_documents(container: ServiceContainer = Depends(get_container)) -> list[DocumentOut]:
    return [_document_out(doc) for doc in container.documents.list_documents()]


@router.delete("/{doc_id}")
def delete_document(
    doc_id: str, container: ServiceContainer = Depends(get_container)
) -> dict[str, bool]:
    container.documents.delete(doc_id)
    return {"deleted": True}


@router.post("/{doc_id}/reindex")
def reindex_document(doc_id: str, container: ServiceContainer = Depends(get_container)) -> dict:
    return container.documents.reindex(doc_id)
