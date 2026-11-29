from app.rag.bm25_index import BM25Encoder


def test_chinese_query_and_document_share_terms():
    encoder = BM25Encoder(backend="jieba")
    document = encoder.embed_documents(["退款政策适用于七天内"])[0]
    query = encoder.embed_query("退款政策")
    assert document.indices
    assert query.indices
    assert set(document.indices) & set(query.indices)


def test_empty_text_returns_empty_sparse_vector():
    encoder = BM25Encoder(backend="jieba")
    vector = encoder.embed_query("   ")
    assert vector.indices == []
    assert vector.values == []


def test_indices_are_stable():
    encoder = BM25Encoder(backend="jieba")
    first = encoder.embed_query("知识库检索")
    second = encoder.embed_query("知识库检索")
    assert first.indices == second.indices
    assert first.values == second.values
