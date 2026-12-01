"""Citation parsing and hard validation against this turn's context."""

from __future__ import annotations

import re

from app.llm.prompts import INSUFFICIENT_SENTINEL, REFUSAL_TEXT
from app.rag.types import Citation, ContextBundle

_REF = re.compile(r"\[(\d+)\]")


def parse_citations(answer: str, bundle: ContextBundle) -> list[Citation]:
    seen: set[int] = set()
    citations: list[Citation] = []
    for match in _REF.finditer(answer):
        index = int(match.group(1))
        if index in seen or not 1 <= index <= len(bundle.items):
            continue
        seen.add(index)
        item = bundle.items[index - 1]
        snippet = item.text[:160]
        citations.append(
            Citation(
                index=index,
                chunk_id=item.chunk_id,
                doc_id=item.doc_id,
                source_file=item.source_file,
                page_label=item.page_label,
                snippet=snippet,
                score=item.score,
            )
        )
    return citations


def strip_invalid_refs(answer: str, bundle: ContextBundle) -> str:
    def replace(match: re.Match[str]) -> str:
        index = int(match.group(1))
        return match.group(0) if 1 <= index <= len(bundle.items) else ""

    return _REF.sub(replace, answer)


def validate(answer: str, bundle: ContextBundle) -> tuple[str, list[Citation], bool]:
    text = (answer or "").strip()
    if not text or INSUFFICIENT_SENTINEL in text:
        return REFUSAL_TEXT, [], True
    cleaned = strip_invalid_refs(text, bundle)
    citations = parse_citations(cleaned, bundle)
    if not citations:
        return REFUSAL_TEXT, [], True
    cleaned = re.sub(r"\s+([，。；！？])", r"\1", cleaned).strip()
    return cleaned, citations, False
