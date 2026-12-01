"""File- and chunk-level deduplication helpers."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from app.ingest.chunker import ChunkDraft


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def content_hash(text: str) -> str:
    normalized = " ".join(text.split())
    return sha256_text(normalized)


@dataclass
class DedupeResult:
    chunks: list[ChunkDraft] = field(default_factory=list)
    duplicate_chunks: int = 0
    cross_doc_duplicate_chunks: int = 0


def dedupe_chunks(
    drafts: list[ChunkDraft], existing_hashes: set[str] | None = None
) -> DedupeResult:
    known = existing_hashes or set()
    seen: set[str] = set()
    kept: list[ChunkDraft] = []
    duplicate_chunks = 0
    cross_doc_duplicate_chunks = 0
    for draft in drafts:
        digest = content_hash(draft.text)
        if digest in seen:
            duplicate_chunks += 1
            continue
        seen.add(digest)
        if digest in known:
            cross_doc_duplicate_chunks += 1
        kept.append(draft)
    for index, draft in enumerate(kept):
        draft.chunk_index = index
    return DedupeResult(
        chunks=kept,
        duplicate_chunks=duplicate_chunks,
        cross_doc_duplicate_chunks=cross_doc_duplicate_chunks,
    )
