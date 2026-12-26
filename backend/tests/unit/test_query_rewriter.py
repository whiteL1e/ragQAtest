import json

from app.rag.query_rewriter import QueryRewriter, heuristic_rewrite


async def test_llm_rewrite_returns_parsed_json(fake_llm):
    rewriter = QueryRewriter(fake_llm)
    result = await rewriter.rewrite("RAG 是什么？", [])
    assert result.rewritten_query == "RAG 是什么？"
    assert result.query_type in {"factoid", "comparison", "exact", "chitchat"}


async def test_invalid_json_falls_back():
    class BadLLM:
        available = True

        async def complete(self, messages, **kwargs):
            return "not json"

    result = await QueryRewriter(BadLLM()).rewrite(
        "它有哪些步骤", [{"role": "user", "content": "RAG 是什么"}]
    )
    assert "RAG 是什么" in result.rewritten_query


async def test_llm_error_falls_back():
    class ErrorLLM:
        available = True

        async def complete(self, messages, **kwargs):
            raise RuntimeError("down")

    result = await QueryRewriter(ErrorLLM()).rewrite("问题", [])
    assert result.rewritten_query == "问题"


def test_heuristic_resolves_pronoun():
    result = heuristic_rewrite("它有哪些步骤", [{"role": "user", "content": "RAG 是什么"}])
    assert "RAG 是什么" in result.rewritten_query
    assert result.query_type == "factoid"


def test_heuristic_keeps_independent_question_standalone():
    history = [{"role": "user", "content": "Kimi K3 有多少参数？"}]
    result = heuristic_rewrite("双编码器和跨编码器分别适合什么场景？", history)
    assert result.rewritten_query == "双编码器和跨编码器分别适合什么场景？"


def test_heuristic_expands_short_follow_ups():
    history = [{"role": "user", "content": "HNSW 怎样检索？"}]
    for question in ("那 ANNOY 呢？", "为什么？", "还有呢？"):
        assert "HNSW 怎样检索？" in heuristic_rewrite(question, history).rewritten_query


def test_heuristic_exact_detection():
    assert heuristic_rewrite('"退款政策"').query_type == "exact"
    assert heuristic_rewrite("文档分块").query_type == "exact"
    assert heuristic_rewrite("文档分块是什么").query_type == "factoid"


def test_heuristic_chitchat_and_comparison_boundaries():
    assert heuristic_rewrite("High availability 怎么实现？").query_type == "factoid"
    assert heuristic_rewrite("你好，请问 RAG 是什么？").query_type == "factoid"
    assert heuristic_rewrite("你好！").query_type == "chitchat"
    assert heuristic_rewrite("“RAG”和“BM25”的区别是什么？").query_type == "comparison"


def test_heuristic_avoids_false_referential_expansion():
    history = [{"role": "user", "content": "Kimi K3 有多少参数？"}]
    for question in ("应该如何配置参数？", "其他方案有哪些？", "其中有哪些限制？"):
        assert heuristic_rewrite(question, history).rewritten_query == question


def test_parsing_enforces_limits():
    payload = json.dumps(
        {
            "rewritten_query": "查询",
            "query_type": "unknown",
            "sub_queries": ["1", "2", "3", "4"],
        }
    )
    parsed = QueryRewriter._parse(payload)
    assert parsed is not None
    assert parsed.query_type == "factoid"
    assert len(parsed.sub_queries) == 3
