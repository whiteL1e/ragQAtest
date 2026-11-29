from app.ingest.chunker import ChunkDraft
from app.ingest.dedupe import content_hash, dedupe_chunks, sha256_bytes


def draft(text: str, index: int = 0) -> ChunkDraft:
    return ChunkDraft(text=text, chunk_index=index)


def test_file_hash_is_stable():
    assert sha256_bytes(b"abc") == sha256_bytes(b"abc")
    assert sha256_bytes(b"abc") != sha256_bytes(b"abd")


def test_within_document_duplicates_are_dropped():
    result = dedupe_chunks([draft("同一段"), draft("同一段"), draft("不同段")])
    assert len(result.chunks) == 2
    assert result.duplicate_chunks == 1
    assert [chunk.chunk_index for chunk in result.chunks] == [0, 1]


def test_cross_document_duplicates_are_counted_but_kept():
    existing = {content_hash("重复段落")}
    result = dedupe_chunks([draft("重复段落"), draft("新段落")], existing)
    assert len(result.chunks) == 2
    assert result.cross_doc_duplicate_chunks == 1


def test_empty_input():
    result = dedupe_chunks([])
    assert result.chunks == []
    assert result.duplicate_chunks == 0
