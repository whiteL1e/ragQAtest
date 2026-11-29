from app.llm.prompts import REFUSAL_TEXT
from app.rag.citations import parse_citations, validate


def test_valid_citations(context_bundle):
    text, citations, refused = validate("退款政策适用于七天内[1]。", context_bundle)
    assert refused is False
    assert citations[0].index == 1
    assert citations[0].chunk_id == "c1"
    assert "[1]" in text


def test_out_of_range_reference_is_removed(context_bundle):
    text, citations, refused = validate("结论[1][9]。", context_bundle)
    assert refused is False
    assert len(citations) == 1
    assert "[9]" not in text


def test_no_valid_reference_triggers_refusal(context_bundle):
    text, citations, refused = validate("没有引用的回答。", context_bundle)
    assert refused is True
    assert text == REFUSAL_TEXT
    assert citations == []


def test_insufficient_sentinel_triggers_refusal(context_bundle):
    text, citations, refused = validate("INSUFFICIENT_EVIDENCE", context_bundle)
    assert refused is True
    assert text == REFUSAL_TEXT


def test_duplicate_references_are_deduplicated(context_bundle):
    citations = parse_citations("[1][1]", context_bundle)
    assert len(citations) == 1


def test_empty_answer_refuses(context_bundle):
    _, _, refused = validate("   ", context_bundle)
    assert refused is True
