"""Pure retrieval / citation / refusal metrics."""

from __future__ import annotations

from collections.abc import Iterable


def recall_at_k(ranked_ids: list[str], gold_ids: Iterable[str], k: int = 5) -> float:
    gold = set(gold_ids)
    if not gold:
        return 0.0
    return 1.0 if any(chunk_id in gold for chunk_id in ranked_ids[:k]) else 0.0


def mrr(ranked_ids: list[str], gold_ids: Iterable[str]) -> float:
    gold = set(gold_ids)
    if not gold:
        return 0.0
    for rank, chunk_id in enumerate(ranked_ids, start=1):
        if chunk_id in gold:
            return 1.0 / rank
    return 0.0


def citation_precision(judgments: Iterable[bool | dict]) -> float:
    values = [_judgment_value(item) for item in judgments]
    if not values:
        return 0.0
    return sum(1 for value in values if value) / len(values)


def answer_citation_accuracy(
    judgments_per_answer: Iterable[Iterable[bool | dict]],
) -> float:
    answers = list(judgments_per_answer)
    if not answers:
        return 0.0
    correct = 0
    for judgments in answers:
        values = [_judgment_value(item) for item in judgments]
        if values and all(values):
            correct += 1
    return correct / len(answers)


def refusal_accuracy(results: Iterable[tuple[bool, bool]]) -> float:
    pairs = list(results)
    if not pairs:
        return 0.0
    return sum(1 for expected, refused in pairs if expected == refused) / len(pairs)


def _judgment_value(item: bool | dict) -> bool:
    if isinstance(item, dict):
        return bool(item.get("supported", False))
    return bool(item)
