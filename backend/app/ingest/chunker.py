"""Chinese-aware recursive chunking with sentence boundaries and overlap."""

from __future__ import annotations

from dataclasses import dataclass

from app.ingest.loaders import ParsedBlock

_SENTENCE_BOUNDARIES = set("。！？；.!?;\n")
_BOUNDARY_WINDOW = 30


@dataclass
class ChunkDraft:
    text: str
    chunk_index: int
    heading_path: str = ""
    page_no: int | None = None
    line_start: int | None = None
    line_end: int | None = None
    char_start: int = 0
    char_end: int = 0


def _boundaries(text: str) -> list[int]:
    return [index + 1 for index, char in enumerate(text) if char in _SENTENCE_BOUNDARIES]


def _choose_end(text: str, start: int, target: int, min_end: int, max_end: int) -> int:
    positions = [p for p in _boundaries(text) if min_end <= p <= max_end]
    if not positions:
        return min(max(target, start + 1), len(text))
    before = [p for p in positions if p <= target]
    if before:
        return before[-1]
    return positions[0]


def _choose_start(text: str, ideal: int, lower: int, upper: int) -> int:
    if ideal <= lower:
        return lower
    positions = [
        p for p in _boundaries(text) if ideal - _BOUNDARY_WINDOW <= p <= ideal + _BOUNDARY_WINDOW
    ]
    if positions:
        best = min(positions, key=lambda p: (abs(p - ideal), p))
        if lower < best < upper:
            return best
    return ideal


class Chunker:
    def __init__(self, chunk_size: int = 500, overlap: int = 80, min_size: int = 80) -> None:
        if overlap >= chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.min_size = min_size

    def chunk_blocks(self, blocks: list[ParsedBlock]) -> list[ChunkDraft]:
        drafts: list[ChunkDraft] = []
        first_text_block: tuple[ParsedBlock, str, int] | None = None
        for block in blocks:
            text = block.text.strip("\n")
            if not text.strip():
                continue
            start_trim = len(block.text) - len(block.text.lstrip("\n"))
            base_offset = block.char_start + start_trim
            if first_text_block is None:
                first_text_block = (block, text, base_offset)
            if len(text) <= self.chunk_size * 1.4 and not self._is_code(block, text):
                self._append_or_merge(drafts, block, text, base_offset)
                continue
            if self._is_code(block, text):
                drafts.append(self._make_draft(drafts, block, text, 0, len(text), base_offset))
                continue
            self._split_block(drafts, block, text, base_offset)
        if not drafts and first_text_block is not None:
            block, text, base_offset = first_text_block
            drafts.append(self._make_draft(drafts, block, text, 0, len(text), base_offset))
        return drafts

    @staticmethod
    def _is_code(block: ParsedBlock, text: str) -> bool:
        return block.is_code or text.lstrip().startswith(("```", "~~~"))

    def _append_or_merge(
        self, drafts: list[ChunkDraft], block: ParsedBlock, text: str, base_offset: int
    ) -> None:
        if len(text) < self.min_size and drafts:
            previous = drafts[-1]
            same_scope = previous.page_no == block.page_no
            if same_scope and len(previous.text) + len(text) <= self.chunk_size * 1.4:
                previous.text = f"{previous.text}\n{text}"
                previous.char_end = base_offset + len(text)
                if block.line_end is not None:
                    previous.line_end = block.line_end
                return
        # Keep short blocks instead of silently dropping leading/cross-page sections.
        drafts.append(self._make_draft(drafts, block, text, 0, len(text), base_offset))

    def _make_draft(
        self,
        drafts: list[ChunkDraft],
        block: ParsedBlock,
        text: str,
        start: int,
        end: int,
        base_offset: int,
    ) -> ChunkDraft:
        chunk_text = text[start:end].strip()
        line_start = None
        line_end = None
        if block.line_start is not None:
            line_start = block.line_start + text[:start].count("\n")
            line_end = line_start + chunk_text.count("\n")
        return ChunkDraft(
            text=chunk_text,
            chunk_index=len(drafts),
            heading_path=block.heading_path,
            page_no=block.page_no,
            line_start=line_start,
            line_end=line_end,
            char_start=base_offset + start,
            char_end=base_offset + end,
        )

    def _split_block(
        self, drafts: list[ChunkDraft], block: ParsedBlock, text: str, base_offset: int
    ) -> None:
        length = len(text)
        start = 0
        while start < length:
            remaining = length - start
            if remaining <= self.chunk_size * 1.4:
                end = length
            else:
                target = start + self.chunk_size
                end = _choose_end(
                    text,
                    start,
                    target,
                    start + max(self.chunk_size // 2, self.min_size),
                    start + int(self.chunk_size * 1.4),
                )
                if end <= start:
                    end = min(start + self.chunk_size, length)
            if end - start < self.min_size and drafts:
                previous = drafts[-1]
                previous.text = f"{previous.text}\n{text[start:end].strip()}"
                previous.char_end = base_offset + end
                if block.line_end is not None:
                    previous.line_end = block.line_end
            else:
                drafts.append(self._make_draft(drafts, block, text, start, end, base_offset))
            if end >= length:
                break
            ideal = max(end - self.overlap, start + 1)
            next_start = _choose_start(text, ideal, start + 1, end)
            while next_start < end and text[next_start].isspace():
                next_start += 1
            if next_start <= start:
                next_start = start + 1
            start = next_start


def chunk_document(
    blocks: list[ParsedBlock],
    *,
    chunk_size: int = 500,
    overlap: int = 80,
    min_size: int = 80,
) -> list[ChunkDraft]:
    return Chunker(chunk_size, overlap, min_size).chunk_blocks(blocks)
