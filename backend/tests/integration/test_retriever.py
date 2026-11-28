from types import SimpleNamespace

import pytest

from app.rag.bm25_index import BM25Encoder
from app.rag.exact_match import ExactMatchIndex
from app.rag.retriever import Retriever


def make_chunks():
    rows = [
        SimpleNamespace(
            id="c1",
            doc_id="d1",
            text="RAG 是检索增强生成。文档分块把长文本切分为片段。",
            source_file="chapter3.md",
            page_no=None,
            line_start=10,
            line_end=12,
            heading_path="RAG 基础",
            chunk_index=0,
            content_hash="h1",
        ),
        SimpleNamespace(
            id="c2",
            doc_id="d1",
            text="退款政策适用于七天内的商品。",
            source_file="chapter1.md",
            page_no=None,
            line_start=1,
            line_end=2,
            heading_path="售后",
            chunk_index=1,
            content_hash="h2",
        ),
    ]
    return rows


@pytest.fixture
def retriever(fake_embedder, fake_reranker):
    from tests.conftest import FakeStore

    store = FakeStore()
    bm25 = BM25Encoder(backend="jieba")
    rows = make_chunks()
    store.upsert_chunks(
        rows,
        fake_embedder.encode_documents([row.text for row in rows]),
        bm25.embed_documents([row.text for row in rows]),
    )
    exact = ExactMatchIndex(chunks=rows)
    return Retriever(
        embedder=fake_embedder,
        store=store,
        bm25=bm25,
        exact=exact,
        reranker=fake_reranker,
        fusion_top_k=2,
        final_top_k=1,
    )


async def test_factoid_retrieval_returns_candidates_and_selected(retriever):
    result = await retriever.retrieve("文档分块是什么", [])
    assert result.query_type == "factoid"
    assert result.candidates
    assert len(result.selected) == 1
    assert result.timings_ms["total_ms"] >= 0


async def test_chitchat_skips_retrieval(retriever):
    result = await retriever.retrieve("你好", [])
    assert result.query_type == "chitchat"
    assert result.candidates == []
    assert result.selected == []


async def test_empty_store_returns_empty(fake_embedder, fake_reranker):
    from tests.conftest import FakeStore

    store = FakeStore()
    retriever = Retriever(
        embedder=fake_embedder,
        store=store,
        bm25=BM25Encoder(backend="jieba"),
        exact=ExactMatchIndex(chunks=[]),
        reranker=fake_reranker,
    )
    result = await retriever.retrieve("不存在的问题", [])
    assert result.candidates == []
    assert result.selected == []
