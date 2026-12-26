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


def test_rerank_preserves_order_around_zero_and_handles_extreme_logits(stub_chunk):
    class MixedLogitModel:
        def predict(self, pairs, batch_size=16):
            return [-0.1, 0.2, -1000.0]

    reranker = Reranker(model=MixedLogitModel())
    candidates = [
        stub_chunk("neg", "负分"),
        stub_chunk("pos", "正分"),
        stub_chunk("ext", "极负分"),
    ]
    output = reranker.rerank("问题", candidates)
    assert [item.chunk_id for item in output] == ["pos", "neg", "ext"]
    assert output[0].score > output[1].score > output[2].score >= 0.0


def test_warmup_invokes_model_predict():
    calls = []

    class RecordingModel:
        def predict(self, pairs, batch_size=16):
            calls.append((pairs, batch_size))
            return [0.0]

    reranker = Reranker(model=RecordingModel())
    reranker.warmup()
    assert len(calls) == 1
