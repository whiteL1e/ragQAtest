"""Document loaders for TXT, Markdown and PDF."""

from __future__ import annotations

import codecs
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from charset_normalizer import from_bytes

from app.core.exceptions import DocParseError, UnsupportedFileError

SUPPORTED_EXTENSIONS = {".txt": "txt", ".md": "md", ".markdown": "md", ".pdf": "pdf"}

_ATX_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")
_PAGE_NUMBER_LINE = re.compile(r"^\s*[-–—]?\s*\d{1,4}\s*[-–—]?\s*$")


@dataclass
class ParsedBlock:
    text: str
    page_no: int | None = None
    line_start: int | None = None
    line_end: int | None = None
    heading_path: str = ""
    char_start: int = 0
    char_end: int = 0
    is_code: bool = False


@dataclass
class ParsedDocument:
    text: str
    blocks: list[ParsedBlock]
    file_type: str
    page_count: int | None = None
    line_map: dict[int, int] = field(default_factory=dict)


def detect_file_type(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileError(f"Unsupported file type: {suffix or 'unknown'}")
    return SUPPORTED_EXTENSIONS[suffix]


def _looks_binary(text: str) -> bool:
    if not text:
        return False
    if "\x00" in text:
        return True
    controls = sum(
        1 for char in text if unicodedata.category(char) in {"Cc", "Cf"} and char not in "\n\t\r"
    )
    return controls / len(text) > 0.1


def decode_text(data: bytes) -> str:
    """Best-effort decoding with explicit fallbacks for Chinese corpora."""
    if not data:
        raise DocParseError("Text file is empty")

    decoded: str | None = None
    for bom, encoding in (
        (codecs.BOM_UTF8, "utf-8-sig"),
        (codecs.BOM_UTF32_LE, "utf-32"),
        (codecs.BOM_UTF32_BE, "utf-32"),
        (codecs.BOM_UTF16_LE, "utf-16"),
        (codecs.BOM_UTF16_BE, "utf-16"),
    ):
        if data.startswith(bom):
            try:
                decoded = data.decode(encoding)
            except UnicodeDecodeError as exc:
                raise DocParseError(f"Unable to decode {encoding} text") from exc
            break

    if decoded is None:
        # Chinese corpora are overwhelmingly UTF-8 or GB18030; trying these
        # first avoids charset-normalizer mislabelling short Chinese samples.
        for encoding in ("utf-8", "gb18030"):
            try:
                decoded = data.decode(encoding)
                break
            except UnicodeDecodeError:
                continue

    if decoded is None:
        match = from_bytes(data).best()
        if match is not None:
            try:
                decoded = str(match)
            except (UnicodeDecodeError, LookupError):  # pragma: no cover - defensive
                decoded = None
    if decoded is None:
        raise DocParseError("Unable to decode text file")
    if _looks_binary(decoded):
        raise DocParseError("File does not look like UTF-8/GB18030 text")
    return decoded


def _load_text(path: Path) -> ParsedDocument:
    text = decode_text(path.read_bytes())
    if not text.strip():
        raise DocParseError("Document is empty")
    lines = text.splitlines(keepends=True)
    line_end = max(len(lines), 1)
    block = ParsedBlock(
        text=text,
        line_start=1,
        line_end=line_end,
        char_start=0,
        char_end=len(text),
    )
    return ParsedDocument(
        text=text,
        blocks=[block],
        file_type="txt",
        line_map={index + 1: len("".join(lines[:index])) for index in range(len(lines))},
    )


def _heading_path(stack: list[tuple[int, str]]) -> str:
    return " > ".join(title for _, title in stack)


def _load_markdown(path: Path) -> ParsedDocument:
    text = decode_text(path.read_bytes())
    if not text.strip():
        raise DocParseError("Document is empty")
    lines = text.splitlines(keepends=False)

    in_code = False
    code_lines: set[int] = set()
    for index, line in enumerate(lines):
        if _FENCE.match(line):
            in_code = not in_code
            code_lines.add(index)
            continue
        if in_code:
            code_lines.add(index)

    sections: list[tuple[int, int, str]] = []
    stack: list[tuple[int, str]] = []
    content_start = 0
    index = 0
    while index < len(lines):
        line = lines[index]
        if index in code_lines:
            index += 1
            continue
        atx = _ATX_HEADING.match(line)
        setext_level = 0
        if (
            index + 1 < len(lines)
            and line.strip()
            and (index + 1) not in code_lines
            and re.match(r"^\s*(=+|-+)\s*$", lines[index + 1])
        ):
            setext_level = 1 if lines[index + 1].strip().startswith("=") else 2
        if atx or setext_level:
            if index > content_start:
                sections.append((content_start, index - 1, _heading_path(stack)))
            if atx:
                level = len(atx.group(1))
                title = atx.group(2).strip()
            else:
                level = setext_level
                title = line.strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            index += 2 if setext_level else 1
            content_start = index
            continue
        index += 1
    if content_start < len(lines):
        sections.append((content_start, len(lines) - 1, _heading_path(stack)))

    blocks: list[ParsedBlock] = []
    offset = 0
    for start, end, heading in sections:
        section_lines = lines[start : end + 1]
        section_text = "\n".join(section_lines)
        if not section_text.strip():
            offset += len(section_text) + 1
            continue
        blocks.append(
            ParsedBlock(
                text=section_text,
                line_start=start + 1,
                line_end=end + 1,
                heading_path=heading,
                char_start=offset,
                char_end=offset + len(section_text),
                is_code=all(i in code_lines for i in range(start, end + 1)),
            )
        )
        offset += len(section_text) + 1

    if not blocks:
        blocks = [
            ParsedBlock(
                text=text, line_start=1, line_end=len(lines), char_start=0, char_end=len(text)
            )
        ]
    return ParsedDocument(
        text=text,
        blocks=blocks,
        file_type="md",
        line_map={index + 1: len("\n".join(lines[:index])) for index in range(len(lines))},
    )


def _load_pdf(path: Path) -> ParsedDocument:
    try:
        import fitz  # type: ignore
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise DocParseError("PyMuPDF is not installed") from exc

    try:
        doc = fitz.open(path)
    except Exception as exc:
        raise DocParseError(f"Unable to open PDF: {exc}") from exc

    try:
        pages = [page.get_text("text") or "" for page in doc]
        page_count = doc.page_count
    finally:
        doc.close()

    if not any(page.strip() for page in pages):
        raise DocParseError("PDF has no text layer")

    counts: dict[str, int] = {}
    for page in pages:
        seen_on_page: set[str] = set()
        for line in page.splitlines():
            stripped = line.strip()
            if not stripped or stripped in seen_on_page:
                continue
            seen_on_page.add(stripped)
            counts[stripped] = counts.get(stripped, 0) + 1

    blocks: list[ParsedBlock] = []
    full_parts: list[str] = []
    offset = 0
    for page_no, page in enumerate(pages, start=1):
        kept: list[str] = []
        for line in page.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if _PAGE_NUMBER_LINE.match(stripped):
                continue
            if counts.get(stripped, 0) >= 3 and len(stripped) < 80:
                continue
            kept.append(line.rstrip())
        page_text = "\n".join(kept)
        if not page_text.strip():
            continue
        blocks.append(
            ParsedBlock(
                text=page_text,
                page_no=page_no,
                char_start=offset,
                char_end=offset + len(page_text),
            )
        )
        full_parts.append(page_text)
        offset += len(page_text) + 1

    if not blocks:
        raise DocParseError("PDF has no text layer")
    return ParsedDocument(
        text="\n".join(full_parts),
        blocks=blocks,
        file_type="pdf",
        page_count=page_count,
    )


def load_document(path: str | Path) -> ParsedDocument:
    path = Path(path)
    if not path.exists():
        raise DocParseError(f"File not found: {path}")
    file_type = detect_file_type(path.name)
    if file_type == "txt":
        return _load_text(path)
    if file_type == "md":
        return _load_markdown(path)
    return _load_pdf(path)


def file_type_from_name(filename: str) -> str:
    return detect_file_type(filename)
