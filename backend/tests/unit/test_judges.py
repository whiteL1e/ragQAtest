import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from eval.judges import CitationJudge


async def test_llm_judge_uses_supported_flag(fake_llm):
    judge = CitationJudge(fake_llm)
    verdict = await judge.judge("问题", "退款政策适用于七天内[1]。", "退款政策适用于七天内。")
    assert verdict["supported"] is True


async def test_judge_error_marks_unsupported():
    class BadJudge:
        available = True

        async def complete(self, messages, **kwargs):
            return "not json"

    judge = CitationJudge(BadJudge())
    verdict = await judge.judge("问题", "句子", "片段")
    assert verdict["supported"] is False
    assert verdict.get("judge_error") is True


async def test_lexical_fallback_supports_overlap():
    judge = CitationJudge(None)
    verdict = await judge.judge("问题", "退款政策适用于七天内。", "退款政策适用于七天内的商品。")
    assert verdict["supported"] is True
    assert "lexical_overlap" in verdict["reason"]


async def test_lexical_fallback_rejects_unrelated():
    judge = CitationJudge(None)
    verdict = await judge.judge("问题", "完全无关的句子内容。", "另一个主题的文本。")
    assert verdict["supported"] is False


def test_parse_handles_string_boolean():
    assert CitationJudge._parse('{"supported": "false", "reason": "no"}')["supported"] is False
    assert CitationJudge._parse('{"supported": "true", "reason": "yes"}')["supported"] is True
