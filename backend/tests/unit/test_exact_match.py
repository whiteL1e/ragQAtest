from types import SimpleNamespace

from app.rag.exact_match import ExactMatchIndex


def make_chunk(chunk_id: str, text: str):
    return SimpleNamespace(
        id=chunk_id,
        doc_id="doc-1",
        text=text,
        source_file="sample.md",
        page_no=None,
        line_start=1,
        line_end=2,
        heading_path="",
        chunk_index=0,
    )


def test_exact_phrase_outranks_partial_match():
    index = ExactMatchIndex(
        chunks=[
            make_chunk("a", "退款政策适用于七天内的商品。"),
            make_chunk("b", "退款流程需要订单号。"),
        ]
    )
    results = index.search('"退款政策"', limit=5)
    assert results
    assert results[0].chunk_id == "a"


def test_fullwidth_and_case_normalization():
    index = ExactMatchIndex(chunks=[make_chunk("a", "ＲＡＧ 是检索增强生成。")])
    results = index.search("rag", limit=5)
    assert results and results[0].chunk_id == "a"


def test_no_match_and_long_query():
    index = ExactMatchIndex(chunks=[make_chunk("a", "只有这些内容。")])
    assert index.search("完全不相关", limit=5) == []
    long_query = "很长" * 200
    assert index.search(long_query, limit=5) == []


def test_refresh_reloads_chunks():
    chunks = [make_chunk("a", "第一版内容")]
    index = ExactMatchIndex(chunks=chunks)
    assert index.search("第一版")
    chunks = [make_chunk("b", "第二版内容")]
    index.refresh(lambda: chunks)
    assert index.search("第一版") == []
    assert index.search("第二版")[0].chunk_id == "b"
