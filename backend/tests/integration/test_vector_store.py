import uuid
from types import SimpleNamespace

import pytest
from qdrant_client import QdrantClient, models

from app.rag.vector_store import QdrantStore

C1 = str(uuid.uuid5(uuid.NAMESPACE_URL, "c1"))
C2 = str(uuid.uuid5(uuid.NAMESPACE_URL, "c2"))


def make_chunk(chunk_id: str, doc_id: str, text: str, index: int = 0):
    return SimpleNamespace(
        id=chunk_id,
        doc_id=doc_id,
        text=text,
        source_file="sample.md",
        file_type="md",
        page_no=None,
        line_start=1,
        line_end=2,
        heading_path="RAG",
        chunk_index=index,
        content_hash=f"h{chunk_id}",
    )


@pytest.fixture
def store(tmp_path):
    client = QdrantClient(path=str(tmp_path / "qdrant"))
    qdrant = QdrantStore(client=client, collection="test_chunks", dim=2)
    try:
        qdrant.ensure_collection()
    except Exception as exc:  # pragma: no cover - local mode limitations
        pytest.skip(f"local qdrant unavailable: {exc}")
    yield qdrant
    client.close()


def test_upsert_search_and_delete(store):
    chunks = [make_chunk(C1, "d1", "alpha"), make_chunk(C2, "d2", "beta")]
    dense = [[1.0, 0.0], [0.0, 1.0]]
    sparse = [
        models.SparseVector(indices=[1], values=[1.0]),
        models.SparseVector(indices=[2], values=[1.0]),
    ]
    assert store.upsert_chunks(chunks, dense, sparse) == 2
    assert store.count() == 2

    hits = store.search_dense([1.0, 0.0], limit=1)
    assert hits[0].chunk_id == C1

    sparse_hits = store.search_sparse([2], [1.0], limit=1)
    assert sparse_hits[0].chunk_id == C2

    filtered = store.search_dense([1.0, 0.0], limit=5, filters={"doc_id": "d2"})
    assert [hit.chunk_id for hit in filtered] == [C2]

    store.delete_by_doc("d1")
    assert store.count() == 1
    assert store.scroll_by_doc("d1") == []
