from app.rag.context_builder import build_context


def test_builds_numbered_context(stub_chunk):
    selected = [
        stub_chunk("a", "第一段内容", chunk_index=0),
        stub_chunk("b", "第二段内容", chunk_index=1),
    ]
    bundle = build_context(selected, max_chars=1000)
    assert len(bundle.items) == 2
    assert bundle.items[0].index == 1
    assert "[1] 来源：" in bundle.text
    assert "[2] 来源：" in bundle.text


def test_truncates_to_budget(stub_chunk):
    selected = [stub_chunk(f"c{i}", "内容" * 200, chunk_index=i) for i in range(5)]
    bundle = build_context(selected, max_chars=600)
    assert len(bundle.text) <= 600
    assert bundle.items


def test_budget_prioritizes_higher_scoring_chunks(stub_chunk):
    selected = [
        stub_chunk("early", "低分前序块" * 30, score=0.2, chunk_index=0),
        stub_chunk("late", "高分核心块" * 30, score=0.95, chunk_index=5),
    ]
    bundle = build_context(selected, max_chars=260, expand_adjacent=False)
    assert [item.chunk_id for item in bundle.items] == ["late"]


def test_adjacent_expansion(stub_chunk):
    selected = [stub_chunk("a", "主块", chunk_index=5)]
    candidates = [selected[0], stub_chunk("b", "相邻块", chunk_index=6)]
    bundle = build_context(selected, candidates, max_chars=1000)
    assert {item.chunk_id for item in bundle.items} == {"a", "b"}


def test_empty_selection():
    bundle = build_context([])
    assert bundle.items == []
    assert bundle.text == ""
