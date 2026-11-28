"""Shared offline fixtures and fakes for the test suite."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import jieba
import pytest

from app.core.config import Settings
from app.rag.bm25_index import BM25Encoder
from app.rag.types import ScoredChunk
from app.services.container import build_services


class FakeEmbedder:
    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim
        self.loaded = True

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        tokens = list(jieba.cut(text)) or list(text)
        for token in tokens:
            digest = hashlib.md5(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dim
            vector[index] += 1.0
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]

    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def encode_query(self, text: str) -> list[float]:
        return self._vector(text)

    def warmup(self) -> None:
        return None


class FakeReranker:
    def rerank(
        self, query: str, candidates: list[ScoredChunk], top_k: int | None = None
    ) -> list[ScoredChunk]:
        if not candidates:
            return []
        query_tokens = {token for token in jieba.cut(query) if token.strip()}
        output = []
        for item in candidates:
            doc_tokens = {token for token in jieba.cut(item.text) if token.strip()}
            overlap = len(query_tokens & doc_tokens) / max(len(query_tokens), 1)
            output.append(
                ScoredChunk(
                    chunk_id=item.chunk_id,
                    doc_id=item.doc_id,
                    source_file=item.source_file,
                    text=item.text,
                    score=round(0.3 + 0.6 * overlap, 6),
                    page_no=item.page_no,
                    line_start=item.line_start,
                    line_end=item.line_end,
                    heading_path=item.heading_path,
                    chunk_index=item.chunk_index,
                    channels=dict(item.channels),
                )
            )
        output.sort(key=lambda item: (-item.score, item.chunk_id))
        return output[:top_k] if top_k is not None else output


class FakeLLM:
    available = True

    def __init__(self, mode: str = "normal") -> None:
        self.mode = mode
        self.calls = 0

    async def complete(self, messages: list[dict[str, str]], **_: object) -> str:
        self.calls += 1
        system = messages[0]["content"]
        user = messages[-1]["content"]
        if "检索查询改写器" in system:
            question = user.split("当前问题：")[-1].strip()
            query_type = "comparison" if "对比" in question else "factoid"
            return json.dumps(
                {
                    "rewritten_query": question,
                    "query_type": query_type,
                    "sub_queries": [],
                },
                ensure_ascii=False,
            )
        if "引用判定器" in system:
            return '{"supported": true, "reason": "ok"}'
        return "模拟回答 [1]"

    async def stream_chat(self, messages: list[dict[str, str]], **_: object):
        self.calls += 1
        if self.mode == "insufficient":
            yield "INSUFFICIENT_EVIDENCE"
            return
        if self.mode == "no_citation":
            yield "这段回答没有任何引用。"
            return
        if "寒暄" in messages[0]["content"]:
            yield "你好！"
            return
        yield "模拟回答"
        yield " [1]"


class FakeStore:
    def __init__(self) -> None:
        self.points: dict[str, tuple[object, list[float], dict[int, float]]] = {}
        self.deleted_docs: list[str] = []
        self.upserted = 0

    def ensure_collection(self) -> None:
        return None

    def ping(self) -> bool:
        return True

    def upsert_chunks(self, chunks, dense_vectors, sparse_vectors) -> int:
        for chunk, dense, sparse in zip(chunks, dense_vectors, sparse_vectors, strict=True):
            indices = list(sparse.indices) if hasattr(sparse, "indices") else []
            values = list(sparse.values) if hasattr(sparse, "values") else []
            self.points[chunk.id] = (chunk, list(dense), dict(zip(indices, values, strict=True)))
        self.upserted = len(self.points)
        return len(chunks)

    def delete_by_doc(self, doc_id: str) -> None:
        self.deleted_docs.append(doc_id)
        for chunk_id, (chunk, _, _) in list(self.points.items()):
            if chunk.doc_id == doc_id:
                del self.points[chunk_id]

    def _chunks(self, filters: dict | None = None):
        for chunk, dense, sparse in self.points.values():
            if filters and any(getattr(chunk, key) != value for key, value in filters.items()):
                continue
            yield chunk, dense, sparse

    def search_dense(self, query_vector, limit=20, filters=None):
        results = []
        for chunk, dense, _ in self._chunks(filters):
            score = sum(a * b for a, b in zip(query_vector, dense, strict=False))
            results.append(self._to_scored(chunk, score))
        results.sort(key=lambda item: (-item.score, item.chunk_id))
        return results[:limit]

    def search_sparse(self, indices, values, limit=20, filters=None):
        query = dict(zip(indices, values, strict=True))
        results = []
        for chunk, _, sparse in self._chunks(filters):
            score = sum(value * sparse.get(index, 0.0) for index, value in query.items())
            if score > 0:
                results.append(self._to_scored(chunk, score))
        results.sort(key=lambda item: (-item.score, item.chunk_id))
        return results[:limit]

    def scroll_by_doc(self, doc_id: str, limit: int = 1000):
        return [self._to_scored(chunk, 1.0) for chunk, _, _ in self._chunks({"doc_id": doc_id})][
            :limit
        ]

    def count(self) -> int:
        return len(self.points)

    @staticmethod
    def _to_scored(chunk, score: float) -> ScoredChunk:
        return ScoredChunk(
            chunk_id=chunk.id,
            doc_id=chunk.doc_id,
            source_file=chunk.source_file,
            text=chunk.text,
            score=score,
            page_no=chunk.page_no,
            line_start=chunk.line_start,
            line_end=chunk.line_end,
            heading_path=chunk.heading_path,
            chunk_index=chunk.chunk_index,
        )


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def fake_reranker() -> FakeReranker:
    return FakeReranker()


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def sample_files(tmp_path: Path) -> dict[str, Path]:
    md = tmp_path / "sample.md"
    md.write_text(
        "# 第3章 用户记忆和知识库\n\n"
        "## RAG 基础\n\n"
        "RAG 是检索增强生成，它把检索结果放进上下文。\n\n"
        "### 文档分块\n\n"
        "文档分块把长文本切分为五百字左右的片段。退款政策适用于七天内的商品。\n\n"
        "```python\n"
        "print('代码块不应被合并')\n"
        "print('第二行')\n"
        "```\n",
        encoding="utf-8",
    )
    txt = tmp_path / "sample.txt"
    txt.write_text(
        "这是一个测试文档，用来验证文本解析、清洗与分块流程。" * 3
        + "\n第二行继续说明退款政策适用于七天内的商品。",
        encoding="utf-8",
    )
    gb = tmp_path / "gb18030.txt"
    gb.write_bytes("中文编码测试。".encode("gb18030"))
    return {"md": md, "txt": txt, "gb": gb}


@pytest.fixture
def sample_pdf(tmp_path: Path) -> Path:
    fitz = pytest.importorskip("fitz")
    path = tmp_path / "sample.pdf"
    doc = fitz.open()
    for page_no in range(1, 4):
        page = doc.new_page()
        page.insert_text((72, 72), "RAG HANDBOOK HEADER")
        page.insert_text(
            (72, 120),
            f"This is page {page_no} body text about retrieval augmented generation. "
            "It contains enough characters to pass the minimum chunk size threshold.",
        )
        page.insert_text((300, 760), str(page_no))
    doc.save(path)
    doc.close()
    return path


@pytest.fixture
def make_container(tmp_path: Path, fake_embedder, fake_reranker, fake_llm):
    def _make(llm=None, rerank_threshold: float = 0.0):
        config = Settings(
            _env_file=None,
            sqlite_path=str(tmp_path / "app.db"),
            upload_dir=str(tmp_path / "uploads"),
            model_warmup=False,
            rerank_score_threshold=rerank_threshold,
            llm_api_key="test-key",
            llm_mode="api",
        )
        store = FakeStore()
        container = build_services(
            config,
            embedder=fake_embedder,
            store=store,
            bm25=BM25Encoder(backend="jieba"),
            reranker=fake_reranker,
            llm=llm or fake_llm,
            sqlite_path=str(tmp_path / "app.db"),
            upload_dir=str(tmp_path / "uploads"),
            init_index=False,
        )
        return container

    return _make


@pytest.fixture
def stub_chunk():
    def _make(
        chunk_id: str,
        text: str,
        *,
        doc_id: str = "doc-1",
        source_file: str = "sample.md",
        score: float = 0.5,
        page_no: int | None = None,
        line_start: int | None = 1,
        line_end: int | None = 2,
        chunk_index: int = 0,
    ) -> ScoredChunk:
        return ScoredChunk(
            chunk_id=chunk_id,
            doc_id=doc_id,
            source_file=source_file,
            text=text,
            score=score,
            page_no=page_no,
            line_start=line_start,
            line_end=line_end,
            heading_path="RAG 基础",
            chunk_index=chunk_index,
        )

    return _make


@pytest.fixture
def context_bundle(stub_chunk):
    from app.rag.types import ContextBundle, ContextItem

    item = stub_chunk("c1", "退款政策适用于七天内。")
    return ContextBundle(
        text=f"[1] 来源：sample.md · 第1-2行\n{item.text}",
        items=[
            ContextItem(
                index=1,
                chunk_id=item.chunk_id,
                doc_id=item.doc_id,
                source_file=item.source_file,
                page_label=item.page_label,
                text=item.text,
                score=item.score,
            )
        ],
    )


def make_chunk_row(chunk_id: str, doc_id: str, text: str, index: int = 0):
    return SimpleNamespace(
        id=chunk_id,
        doc_id=doc_id,
        text=text,
        source_file="sample.md",
        page_no=None,
        line_start=1,
        line_end=2,
        heading_path="",
        chunk_index=index,
    )
