from app.rag.embeddings import EmbeddingService


class FakeModel:
    def __init__(self):
        self.calls = 0
        self.max_seq_length = None

    def encode(self, texts, **kwargs):
        self.calls += 1
        assert kwargs["normalize_embeddings"] is True
        return [[1.0] + [0.0] * 1023 for _ in texts]


def test_encode_documents_uses_batch_and_normalization():
    model = FakeModel()
    service = EmbeddingService(model=model, batch_size=8)
    vectors = service.encode_documents(["一", "二"])
    assert len(vectors) == 2
    assert len(vectors[0]) == 1024
    assert model.calls == 1


def test_empty_input_does_not_load_model():
    model = FakeModel()
    service = EmbeddingService(model=model)
    assert service.encode_documents([]) == []
    assert model.calls == 0


def test_query_encode_returns_single_vector():
    service = EmbeddingService(model=FakeModel())
    vector = service.encode_query("RAG")
    assert len(vector) == 1024
