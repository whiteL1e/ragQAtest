"""Shared RAG value objects."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ScoredChunk:
    chunk_id: str
    doc_id: str
    source_file: str
    text: str
    score: float = 0.0
    page_no: int | None = None
    line_start: int | None = None
    line_end: int | None = None
    heading_path: str = ""
    chunk_index: int | None = None
    channels: dict[str, int] = field(default_factory=dict)

    @property
    def page_label(self) -> str:
        if self.page_no is not None:
            return f"第{self.page_no}页"
        if self.line_start is not None:
            if self.line_end is not None and self.line_end != self.line_start:
                return f"第{self.line_start}-{self.line_end}行"
            return f"第{self.line_start}行"
        return "未知位置"

    def to_payload(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "chunk_id": self.chunk_id,
            "source_file": self.source_file,
            "page_no": self.page_no,
            "line_start": self.line_start,
            "line_end": self.line_end,
            "heading_path": self.heading_path,
            "text": self.text,
            "chunk_index": self.chunk_index,
        }


@dataclass
class RetrievalResult:
    candidates: list[ScoredChunk] = field(default_factory=list)
    selected: list[ScoredChunk] = field(default_factory=list)
    rewritten_query: str = ""
    query_type: str = "factoid"
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def max_score(self) -> float:
        return max((item.score for item in self.selected), default=0.0)


@dataclass
class ContextItem:
    index: int
    chunk_id: str
    doc_id: str
    source_file: str
    page_label: str
    text: str
    score: float = 0.0


@dataclass
class ContextBundle:
    text: str = ""
    items: list[ContextItem] = field(default_factory=list)


@dataclass
class Citation:
    index: int
    chunk_id: str
    doc_id: str
    source_file: str
    page_label: str
    snippet: str
    score: float | None = None

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "source_file": self.source_file,
            "page_label": self.page_label,
            "snippet": self.snippet,
            "score": self.score,
        }


@dataclass
class GeneratedAnswer:
    text: str
    citations: list[Citation] = field(default_factory=list)
    refused: bool = False
    mode: str = "llm"
    timings: dict[str, float] = field(default_factory=dict)


@dataclass
class GenerationEvent:
    type: str
    text: str = ""
    answer: GeneratedAnswer | None = None
