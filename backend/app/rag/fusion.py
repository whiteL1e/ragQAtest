"""Weighted Reciprocal Rank Fusion."""

from __future__ import annotations

from app.rag.types import ScoredChunk


def rrf_fuse(
    channel_results: dict[str, list[ScoredChunk]],
    weights: dict[str, float],
    k: int = 60,
    limit: int = 20,
) -> list[ScoredChunk]:
    if not channel_results:
        return []
    merged: dict[str, ScoredChunk] = {}
    scores: dict[str, float] = {}
    ranks: dict[str, dict[str, int]] = {}
    for channel, items in channel_results.items():
        weight = float(weights.get(channel, 1.0))
        if weight == 0:
            continue
        seen: set[str] = set()
        rank = 0
        for item in items:
            if item.chunk_id in seen:
                continue
            seen.add(item.chunk_id)
            rank += 1
            scores[item.chunk_id] = scores.get(item.chunk_id, 0.0) + weight / (k + rank)
            ranks.setdefault(item.chunk_id, {})[channel] = rank
            if item.chunk_id not in merged:
                merged[item.chunk_id] = ScoredChunk(
                    chunk_id=item.chunk_id,
                    doc_id=item.doc_id,
                    source_file=item.source_file,
                    text=item.text,
                    page_no=item.page_no,
                    line_start=item.line_start,
                    line_end=item.line_end,
                    heading_path=item.heading_path,
                    chunk_index=item.chunk_index,
                )
    output: list[ScoredChunk] = []
    for chunk_id, item in merged.items():
        item.score = round(scores.get(chunk_id, 0.0), 10)
        item.channels = dict(ranks.get(chunk_id, {}))
        output.append(item)
    output.sort(key=lambda item: (-item.score, item.chunk_id))
    return output[:limit]


def merge_ranked(lists: list[list[ScoredChunk]]) -> list[ScoredChunk]:
    """Merge several ranked lists per channel, keeping the best score per chunk."""
    best: dict[str, ScoredChunk] = {}
    for items in lists:
        for item in items:
            current = best.get(item.chunk_id)
            if current is None or item.score > current.score:
                best[item.chunk_id] = item
    return sorted(best.values(), key=lambda item: (-item.score, item.chunk_id))
