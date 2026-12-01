import pytest

from app.rag.fusion import merge_ranked, rrf_fuse


def chunk(chunk_id: str, score: float = 0.0):
    from app.rag.types import ScoredChunk

    return ScoredChunk(chunk_id=chunk_id, doc_id="d", source_file="f", text=chunk_id, score=score)


def test_weighted_rrf_scores_and_order():
    results = rrf_fuse(
        {
            "dense": [chunk("a"), chunk("b"), chunk("c")],
            "sparse": [chunk("c")],
        },
        {"dense": 1.0, "sparse": 1.0},
        k=60,
    )
    assert [item.chunk_id for item in results] == ["c", "a", "b"]
    assert results[0].score == pytest.approx(1 / 63 + 1 / 61)


def test_missing_channel_and_zero_weight():
    results = rrf_fuse({"dense": [chunk("a")]}, {"dense": 0.0}, k=60)
    assert results == []


def test_empty_input():
    assert rrf_fuse({}, {}) == []


def test_duplicate_ids_within_channel_counted_once():
    results = rrf_fuse({"dense": [chunk("a"), chunk("a")]}, {"dense": 1.0}, k=60)
    assert len(results) == 1
    assert results[0].score == pytest.approx(1 / 61)


def test_merge_ranked_keeps_best_score():
    merged = merge_ranked([[chunk("a", 0.2), chunk("b", 0.9)], [chunk("a", 0.8)]])
    assert [item.chunk_id for item in merged] == ["b", "a"]
    assert merged[1].score == 0.8
