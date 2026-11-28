"""In-memory exact phrase / substring matching channel."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Iterable
from typing import Any

from app.rag.bm25_index import tokenize
from app.rag.types import ScoredChunk

_QUOTES = re.compile(r"[\"'“”‘’`]([^\"'“”‘’`]{1,200})[\"'“”‘’`]")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    return re.sub(r"\s+", "", text)


def _row_to_chunk(row: Any) -> ScoredChunk:
    return ScoredChunk(
        chunk_id=row.id,
        doc_id=row.doc_id,
        source_file=row.source_file,
        text=row.text,
        page_no=row.page_no,
        line_start=row.line_start,
        line_end=row.line_end,
        heading_path=row.heading_path,
        chunk_index=row.chunk_index,
    )


class ExactMatchIndex:
    def __init__(
        self,
        loader: Callable[[], Iterable[Any]] | None = None,
        *,
        chunks: Iterable[Any] | None = None,
    ) -> None:
        self._loader = loader
        self._entries: list[tuple[ScoredChunk, str, set[str]]] = []
        if chunks is not None:
            self.set_chunks(chunks)

    def set_chunks(self, chunks: Iterable[Any]) -> None:
        entries: list[tuple[ScoredChunk, str, set[str]]] = []
        for row in chunks:
            chunk = _row_to_chunk(row) if not isinstance(row, ScoredChunk) else row
            normalized = normalize(chunk.text)
            tokens = set(tokenize(chunk.text))
            entries.append((chunk, normalized, tokens))
        self._entries = entries

    def refresh(self, loader: Callable[[], Iterable[Any]] | None = None) -> None:
        if loader is not None:
            self._loader = loader
        if self._loader is None:
            return
        self.set_chunks(self._loader())

    def __len__(self) -> int:
        return len(self._entries)

    def search(self, query: str, limit: int = 10) -> list[ScoredChunk]:
        query = query.strip()[:200]
        if not query or not self._entries:
            return []
        quoted = _QUOTES.search(query)
        phrase = quoted.group(1) if quoted else query
        normalized_phrase = normalize(phrase)
        query_tokens = set(tokenize(phrase))
        if not normalized_phrase:
            return []

        results: list[ScoredChunk] = []
        for chunk, normalized_text, tokens in self._entries:
            if normalized_phrase in normalized_text:
                score = 1.0 + min(len(normalized_phrase) / 100.0, 0.5)
            elif query_tokens:
                overlap = len(query_tokens & tokens) / len(query_tokens)
                if overlap < 0.3:
                    continue
                score = overlap * 0.5
            else:
                continue
            item = ScoredChunk(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                source_file=chunk.source_file,
                text=chunk.text,
                score=score,
                page_no=chunk.page_no,
                line_start=chunk.line_start,
                line_end=chunk.line_end,
                heading_path=chunk.heading_path,
                chunk_index=chunk.chunk_index,
            )
            results.append(item)
        results.sort(key=lambda item: (-item.score, item.chunk_id))
        return results[:limit]
