import pytest

from app.rag.reranker import Reranker


class FakeCrossEncoder:
    def predict(self, pairs, batch_size=16):
        return [2.0, 0.0][: len(pairs)]


def test_rerank_applies_sigmoid_and_order(stub_chunk):
    reranker = Reranker(model=FakeCrossEncoder())
    candidates = [stub_chunk("a", "无关内容"), stub_chunk("b", "相关内容")]
    output = reranker.rerank("问题", candidates)
    assert [item.chunk_id for item in output] == ["a", "b"]
    assert output[0].score == pytest.approx(0.880797, rel=1e-4)
    assert 0.0 <= output[1].score <= 1.0


def test_rerank_top_k(stub_chunk):
    reranker = Reranker(model=FakeCrossEncoder())
    output = reranker.rerank("q", [stub_chunk("a", "x"), stub_chunk("b", "y")], top_k=1)
    assert len(output) == 1


def test_empty_candidates_do_not_load_model():
    reranker = Reranker(model=None)

    class Exploding:
        pass

    reranker._model = Exploding()
    assert reranker.rerank("q", []) == []
