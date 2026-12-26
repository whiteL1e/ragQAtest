"""Text normalisation that protects Markdown structure and code blocks."""

from __future__ import annotations

import re
import unicodedata

_FENCE = re.compile(r"^\s*(```|~~~)")
_STRUCTURAL_START = re.compile(r"^\s*(#{1,6}\s|[-*+]\s|\d+[.)]\s|>|\||```|~~~)")
_SENTENCE_END = tuple("。！？；.!?;:：")
_HEADING_LINE = re.compile(r"^\s*#{1,6}\s")


def _is_code_line(line: str) -> bool:
    return bool(_FENCE.match(line))


def clean_text(text: str) -> str:
    """Normalise text without destroying paragraphs, headings or fenced code."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u3000", " ")

    cleaned_chars: list[str] = []
    for char in text:
        category = unicodedata.category(char)
        if char in "\n\t":
            cleaned_chars.append(char)
        elif category in {"Cc", "Cf"}:
            continue
        else:
            cleaned_chars.append(char)
    text = "".join(cleaned_chars)

    raw_lines = [line.rstrip() for line in text.split("\n")]
    merged: list[str] = []
    in_code = False
    for line in raw_lines:
        is_fence = _is_code_line(line)
        if is_fence:
            in_code = not in_code
            merged.append(line)
            continue
        if in_code:
            merged.append(line)
            continue
        if not line.strip():
            merged.append("")
            continue
        if merged:
            previous = merged[-1]
            previous_stripped = previous.strip()
            current_stripped = line.strip()
            joinable = (
                previous_stripped
                and not previous_stripped.endswith(_SENTENCE_END)
                and not previous_stripped.endswith(("|", ">", "```", "~~~"))
                and not _HEADING_LINE.match(previous)
                and not _STRUCTURAL_START.match(line)
                and not _STRUCTURAL_START.match(previous)
                and not re.match(r"^\s*(=+|-+)\s*$", line)
            )
            if joinable:
                join_ascii = (
                    previous[-1].isascii()
                    and previous[-1].isalnum()
                    and current_stripped[0].isascii()
                    and current_stripped[0].isalnum()
                )
                separator = " " if join_ascii else ""
                merged[-1] = previous + separator + current_stripped
                continue
        merged.append(line)

    output: list[str] = []
    in_code = False
    blank_run = 0
    for line in merged:
        if _is_code_line(line):
            in_code = not in_code
            output.append(line)
            blank_run = 0
            continue
        if in_code:
            output.append(line)
            continue
        if not line.strip():
            blank_run += 1
            if blank_run <= 2:
                output.append("")
            continue
        blank_run = 0
        output.append(line)

    result = "\n".join(output)
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result.strip("\n")
