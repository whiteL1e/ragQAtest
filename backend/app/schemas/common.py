"""Pydantic schemas shared by the API layer."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class ErrorInfo(BaseModel):
    code: str
    message: str
    details: object | None = None
    request_id: str | None = None


class ErrorResponse(BaseModel):
    error: ErrorInfo


class HealthResponse(BaseModel):
    status: str
    checks: dict[str, bool]


class SessionCreate(BaseModel):
    title: str | None = None


class SessionRename(BaseModel):
    title: str = Field(min_length=1, max_length=256)


class SessionOut(BaseModel):
    id: str
    title: str
    created_at: datetime
    updated_at: datetime


class MessageOut(BaseModel):
    id: str
    session_id: str
    role: str
    content: str
    citations: list[dict] = Field(default_factory=list)
    created_at: datetime


class ChatRequest(BaseModel):
    session_id: str
    message: str = Field(min_length=1, max_length=8000)
    top_k: int | None = Field(default=None, ge=1, le=10)


class CitationOut(BaseModel):
    index: int
    chunk_id: str
    doc_id: str
    source_file: str
    page_label: str
    snippet: str
    score: float | None = None


class DocumentOut(BaseModel):
    id: str
    filename: str
    file_type: str
    chunk_count: int
    status: str
    page_count: int | None = None
    size_bytes: int = 0
    created_at: datetime


class IngestReportOut(BaseModel):
    status: str
    doc_id: str | None = None
    chunk_count: int = 0
    duplicate_chunks: int = 0
    cross_doc_duplicate_chunks: int = 0
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None
