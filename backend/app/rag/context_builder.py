"""Assemble a bounded, numbered context from retrieved chunks."""

from __future__ import annotations

from app.core.config import settings
from app.rag.types import ContextBundle, ContextItem, ScoredChunk


def build_context(
    selected: list[ScoredChunk],
    candidates: list[ScoredChunk] | None = None,
    *,
    max_chars: int | None = None,
    expand_adjacent: bool = True,
) -> ContextBundle:
    budget = settings.context_max_chars if max_chars is None else max_chars
    if not selected or budget <= 0:
        return ContextBundle()

    # Allocate budget by relevance first so low-scoring early/adjacent chunks
    # cannot crowd out higher-scoring selected chunks.
    primary: list[ScoredChunk] = []
    seen: set[str] = set()
    for item in sorted(selected, key=lambda chunk: (-chunk.score, chunk.chunk_id)):
        if item.chunk_id not in seen:
            seen.add(item.chunk_id)
            primary.append(item)

    adjacent: list[ScoredChunk] = []
    if expand_adjacent and candidates:
        for item in primary:
            if item.chunk_index is None:
                continue
            for candidate in candidates:
                if candidate.chunk_id in seen or candidate.doc_id != item.doc_id:
                    continue
                if candidate.chunk_index is None:
                    continue
                if abs(candidate.chunk_index - item.chunk_index) == 1:
                    seen.add(candidate.chunk_id)
                    adjacent.append(candidate)

    adjacent.sort(key=lambda chunk: (-chunk.score, chunk.chunk_id))
    chosen: list[ScoredChunk] = []
    used = 0
    for item in (*primary, *adjacent):
        text = item.text.strip()
        if not text:
            continue
        index = len(chosen) + 1
        header = f"[{index}] 来源：{item.source_file} · {item.page_label}\n"
        separator = 2 if chosen else 0
        remaining = budget - used - separator - len(header)
        if remaining <= 0:
            break
        if len(text) > remaining:
            if item in adjacent:
                continue
            if chosen:
                break
            text = text[:remaining]
        chosen.append(item)
        used += separator + len(header) + len(text)

    chosen.sort(
        key=lambda item: (item.source_file, item.chunk_index if item.chunk_index is not None else 0)
    )

    items: list[ContextItem] = []
    parts: list[str] = []
    used = 0
    for item in chosen:
        text = item.text.strip()
        if not text:
            continue
        index = len(items) + 1
        header = f"[{index}] 来源：{item.source_file} · {item.page_label}\n"
        separator = 2 if parts else 0
        remaining = budget - used - separator - len(header)
        if remaining <= 0:
            break
        if len(text) > remaining:
            text = text[:remaining]
        block = header + text
        if used + separator + len(block) > budget and items:
            break
        items.append(
            ContextItem(
                index=index,
                chunk_id=item.chunk_id,
                doc_id=item.doc_id,
                source_file=item.source_file,
                page_label=item.page_label,
                text=text,
                score=item.score,
            )
        )
        parts.append(block)
        used += separator + len(block)
    return ContextBundle(text="\n\n".join(parts), items=items)
