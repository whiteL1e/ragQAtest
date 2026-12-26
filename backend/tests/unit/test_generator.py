from app.llm.prompts import REFUSAL_TEXT
from app.rag.generator import GroundedGenerator
from app.rag.types import RetrievalResult


async def collect(generator, question, result, bundle, history=None):
    events = []
    async for event in generator:
        events.append(event)
    return events


def make_result(stub_chunk, score=0.9, query_type="factoid"):
    item = stub_chunk("c1", "退款政策适用于七天内。", score=score)
    return RetrievalResult(candidates=[item], selected=[item], query_type=query_type)


async def test_normal_generation_has_citation(fake_llm, context_bundle, stub_chunk):
    generator = GroundedGenerator(fake_llm, score_threshold=0.25, llm_mode="api")
    events = [
        event async for event in generator.generate("问题", make_result(stub_chunk), context_bundle)
    ]
    assert events[-1].type == "done"
    answer = events[-1].answer
    assert answer.refused is False
    assert len(answer.citations) == 1
    assert answer.mode == "llm"


async def test_insufficient_sentinel_becomes_refusal(context_bundle, stub_chunk):
    from tests.conftest import FakeLLM

    generator = GroundedGenerator(FakeLLM("insufficient"), score_threshold=0.25, llm_mode="api")
    events = [
        event async for event in generator.generate("问题", make_result(stub_chunk), context_bundle)
    ]
    answer = events[-1].answer
    assert answer.refused is True
    assert answer.text == REFUSAL_TEXT


async def test_streaming_insufficient_sentinel_does_not_leak(context_bundle, stub_chunk):
    class SplitSentinelLLM:
        available = True

        async def stream_chat(self, messages, **kwargs):
            for token in ("INSUFFICIENT", "_", "EVIDENCE"):
                yield token

    generator = GroundedGenerator(SplitSentinelLLM(), score_threshold=0.25, llm_mode="api")
    events = [
        event async for event in generator.generate("问题", make_result(stub_chunk), context_bundle)
    ]
    deltas = "".join(event.text for event in events if event.type == "delta")
    assert "INSUFFICIENT" not in deltas
    assert events[-1].answer.refused is True
    assert events[-1].answer.text == REFUSAL_TEXT


async def test_low_score_refuses_without_calling_llm(context_bundle, stub_chunk):
    from tests.conftest import FakeLLM

    llm = FakeLLM()
    generator = GroundedGenerator(llm, score_threshold=0.95)
    events = [
        event
        async for event in generator.generate(
            "问题", make_result(stub_chunk, score=0.5), context_bundle
        )
    ]
    assert events[-1].answer.refused is True
    assert llm.calls == 0


async def test_extractive_mode_without_llm(context_bundle, stub_chunk):
    generator = GroundedGenerator(None, score_threshold=0.25, llm_mode="extractive")
    events = [
        event async for event in generator.generate("问题", make_result(stub_chunk), context_bundle)
    ]
    answer = events[-1].answer
    assert answer.mode == "extractive"
    assert answer.citations
    assert answer.refused is False


def test_select_sentences_prefers_query_overlap_and_keeps_order():
    from app.rag.generator import select_sentences, split_sentences

    text = "项目背景介绍。Kimi K3 总参数量约为 2.8 万亿。发布窗口固定在周二。"
    sentences = split_sentences(text)
    assert sentences == [
        "项目背景介绍。",
        "Kimi K3 总参数量约为 2.8 万亿。",
        "发布窗口固定在周二。",
    ]
    picked = select_sentences("Kimi K3 有多少参数？", sentences, limit=2)
    assert picked == ["Kimi K3 总参数量约为 2.8 万亿。"]
    both = select_sentences("Kimi K3 的发布窗口和参数量？", sentences, limit=2)
    assert both == ["Kimi K3 总参数量约为 2.8 万亿。", "发布窗口固定在周二。"]


async def test_extractive_picks_answer_sentence_and_cites_each_line(stub_chunk):
    from app.rag.types import ContextBundle, ContextItem

    chunk = stub_chunk(
        "c1",
        "本章介绍检索增强生成的背景与动机。"
        "Kimi K3 采用混合专家架构，总参数量约为 2.8 万亿。"
        "最后给出实践建议。",
    )
    item = ContextItem(
        index=1,
        chunk_id=chunk.chunk_id,
        doc_id=chunk.doc_id,
        source_file=chunk.source_file,
        page_label=chunk.page_label,
        text=chunk.text,
        score=chunk.score,
    )
    bundle = ContextBundle(text=f"[1] {chunk.text}", items=[item])
    result = RetrievalResult(candidates=[chunk], selected=[chunk], query_type="factoid")

    generator = GroundedGenerator(None, score_threshold=0.25, llm_mode="extractive")
    events = [event async for event in generator.generate("Kimi K3 有多少参数？", result, bundle)]
    answer = events[-1].answer
    assert "2.8 万亿" in answer.text
    bullets = [line for line in answer.text.splitlines() if line.startswith("- ")]
    assert bullets and all(line.endswith("[1]") for line in bullets)


async def test_answer_without_citation_is_refused(context_bundle, stub_chunk):
    from tests.conftest import FakeLLM

    generator = GroundedGenerator(FakeLLM("no_citation"), score_threshold=0.25, llm_mode="api")
    events = [
        event async for event in generator.generate("问题", make_result(stub_chunk), context_bundle)
    ]
    assert events[-1].answer.refused is True


async def test_chitchat_has_no_citations(context_bundle, stub_chunk, fake_llm):
    generator = GroundedGenerator(fake_llm, score_threshold=0.25, llm_mode="api")
    result = RetrievalResult(query_type="chitchat")
    events = [event async for event in generator.generate("你好", result, context_bundle)]
    answer = events[-1].answer
    assert answer.mode == "chitchat"
    assert answer.refused is False
    assert answer.citations == []
