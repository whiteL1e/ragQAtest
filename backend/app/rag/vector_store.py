"""Qdrant collection management and dense/sparse search."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from qdrant_client import QdrantClient, models

from app.core.config import settings
from app.core.logging import log_event
from app.rag.types import ScoredChunk

DENSE = "dense"
SPARSE = "sparse"


def _match_filter(filters: dict[str, Any] | None) -> models.Filter | None:
    if not filters:
        return None
    must = []
    for key, value in filters.items():
        if value is None:
            continue
        must.append(models.FieldCondition(key=key, match=models.MatchValue(value=value)))
    return models.Filter(must=must) if must else None


def _to_chunk(point: Any) -> ScoredChunk:
    payload = point.payload or {}
    return ScoredChunk(
        chunk_id=str(payload.get("chunk_id", point.id)),
        doc_id=str(payload.get("doc_id", "")),
        source_file=str(payload.get("source_file", "")),
        text=str(payload.get("text", "")),
        score=float(getattr(point, "score", 0.0) or 0.0),
        page_no=payload.get("page_no"),
        line_start=payload.get("line_start"),
        line_end=payload.get("line_end"),
        heading_path=str(payload.get("heading_path", "")),
        chunk_index=payload.get("chunk_index"),
    )


class QdrantStore:
    def __init__(
        self,
        url: str | None = None,
        api_key: str | None = None,
        collection: str | None = None,
        *,
        dim: int = 1024,
        client: QdrantClient | None = None,
    ) -> None:
        self.collection = collection or settings.qdrant_collection
        self.dim = dim
        if client is not None:
            self.client = client
        else:
            self.client = QdrantClient(
                url=url or settings.qdrant_url,
                api_key=(api_key or settings.qdrant_api_key) or None,
                timeout=30,
            )

    def ensure_collection(self) -> None:
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config={
                    DENSE: models.VectorParams(size=self.dim, distance=models.Distance.COSINE)
                },
                sparse_vectors_config={
                    SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)
                },
            )
            for field, schema in (
                ("doc_id", models.PayloadSchemaType.KEYWORD),
                ("source_file", models.PayloadSchemaType.KEYWORD),
                ("file_type", models.PayloadSchemaType.KEYWORD),
                ("page_no", models.PayloadSchemaType.INTEGER),
                ("content_hash", models.PayloadSchemaType.KEYWORD),
            ):
                try:
                    self.client.create_payload_index(
                        collection_name=self.collection,
                        field_name=field,
                        field_schema=schema,
                    )
                except Exception as exc:  # pragma: no cover - local mode differences
                    log_event("payload_index_skipped", field=field, error=str(exc))
            return
        info = self.client.get_collection(self.collection)
        vectors = info.config.params.vectors
        dense = vectors.get(DENSE) if isinstance(vectors, dict) else vectors
        if dense is not None and getattr(dense, "size", self.dim) != self.dim:
            raise ValueError("Existing collection dense dimension mismatch")

    def ping(self) -> bool:
        try:
            self.client.get_collection(self.collection)
            return True
        except Exception:
            return False

    def upsert_chunks(
        self,
        chunks: Iterable[Any],
        dense_vectors: list[list[float]],
        sparse_vectors: list[models.SparseVector],
    ) -> int:
        chunk_list = list(chunks)
        if not (len(chunk_list) == len(dense_vectors) == len(sparse_vectors)):
            raise ValueError("chunk/vector count mismatch")
        points = []
        for chunk, dense, sparse in zip(chunk_list, dense_vectors, sparse_vectors, strict=True):
            points.append(
                models.PointStruct(
                    id=chunk.id,
                    vector={DENSE: dense, SPARSE: sparse},
                    payload={
                        "doc_id": chunk.doc_id,
                        "chunk_id": chunk.id,
                        "source_file": chunk.source_file,
                        "file_type": getattr(chunk, "file_type", None),
                        "page_no": chunk.page_no,
                        "line_start": chunk.line_start,
                        "line_end": chunk.line_end,
                        "heading_path": chunk.heading_path,
                        "text": chunk.text,
                        "content_hash": chunk.content_hash,
                        "chunk_index": chunk.chunk_index,
                    },
                )
            )
        for start in range(0, len(points), 64):
            self.client.upsert(
                collection_name=self.collection,
                points=points[start : start + 64],
                wait=True,
            )
        return len(points)

    def delete_by_doc(self, doc_id: str) -> None:
        self.client.delete(
            collection_name=self.collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))
                    ]
                )
            ),
            wait=True,
        )

    def _query(self, **kwargs: Any) -> list[ScoredChunk]:
        if hasattr(self.client, "query_points"):
            response = self.client.query_points(collection_name=self.collection, **kwargs)
            points = response.points
        else:  # pragma: no cover - compatibility with older clients
            points = self.client.search(collection_name=self.collection, **kwargs)
        return [_to_chunk(point) for point in points]

    def search_dense(
        self,
        query_vector: list[float],
        limit: int = 20,
        filters: dict[str, Any] | None = None,
    ) -> list[ScoredChunk]:
        return self._query(
            query=query_vector,
            using=DENSE,
            limit=limit,
            query_filter=_match_filter(filters),
            with_payload=True,
        )

    def search_sparse(
        self,
        indices: list[int],
        values: list[float],
        limit: int = 20,
        filters: dict[str, Any] | None = None,
    ) -> list[ScoredChunk]:
        return self._query(
            query=models.SparseVector(indices=indices, values=values),
            using=SPARSE,
            limit=limit,
            query_filter=_match_filter(filters),
            with_payload=True,
        )

    def scroll_by_doc(self, doc_id: str, limit: int = 1000) -> list[ScoredChunk]:
        chunks: list[ScoredChunk] = []
        offset = None
        scroll_filter = _match_filter({"doc_id": doc_id})
        while True:
            points, next_offset = self.client.scroll(
                collection_name=self.collection,
                scroll_filter=scroll_filter,
                limit=limit,
                offset=offset,
                with_payload=True,
            )
            chunks.extend(_to_chunk(point) for point in points)
            if next_offset is None or not points:
                break
            offset = next_offset
        return chunks

    def count(self) -> int:
        return int(self.client.count(self.collection, exact=True).count)
