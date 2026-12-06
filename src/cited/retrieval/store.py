import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    Fusion,
    FusionQuery,
    MatchAny,
    MatchValue,
    Modifier,
    PayloadSchemaType,
    PointStruct,
    Prefetch,
    Range,
    ScoredPoint,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from cited.config import Settings

DENSE = "dense"
SPARSE = "bm25"
CHUNK_NAMESPACE = uuid.UUID("6f1c2a57-3d0e-4b0a-9a53-6c1d5b7e2f84")
SCROLL_PAGE = 1000


@dataclass(frozen=True)
class StoredChunk:
    doc_id: str
    chunk_index: int
    payload: dict[str, Any]
    dense: list[float]
    sparse: SparseVector


def chunk_id(doc_id: str, chunk_index: int) -> str:
    return str(uuid.uuid5(CHUNK_NAMESPACE, f"{doc_id}:{chunk_index}"))


def connect(settings: Settings) -> QdrantClient:
    api_key = settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None
    return QdrantClient(url=settings.qdrant_url, api_key=api_key or None)


class CollectionMismatchError(RuntimeError):
    pass


class ChunkStore:
    def __init__(self, client: QdrantClient, collection: str) -> None:
        self.client = client
        self.collection = collection

    def collection_exists(self) -> bool:
        return self.client.collection_exists(self.collection)

    def ensure_collection(self, dense_dim: int) -> None:
        if self.collection_exists():
            self._check_dense_dim(dense_dim)
            return
        self.client.create_collection(
            self.collection,
            vectors_config={DENSE: VectorParams(size=dense_dim, distance=Distance.COSINE)},
            sparse_vectors_config={SPARSE: SparseVectorParams(modifier=Modifier.IDF)},
        )
        indexes = {
            "doc_id": PayloadSchemaType.KEYWORD,
            "allowed_groups": PayloadSchemaType.KEYWORD,
            "chunk_index": PayloadSchemaType.INTEGER,
        }
        for field, schema in indexes.items():
            self.client.create_payload_index(self.collection, field, field_schema=schema)

    def _check_dense_dim(self, dense_dim: int) -> None:
        vectors = self.client.get_collection(self.collection).config.params.vectors
        existing = vectors[DENSE].size if isinstance(vectors, dict) else None
        if existing != dense_dim:
            raise CollectionMismatchError(
                f"collection {self.collection!r} has dense size {existing}, "
                f"but the embedder produces {dense_dim}; use a new collection or recreate it"
            )

    def existing_hashes(self) -> dict[str, str]:
        hashes: dict[str, str] = {}
        offset = None
        while True:
            points, offset = self.client.scroll(
                self.collection,
                limit=SCROLL_PAGE,
                offset=offset,
                with_payload=["doc_id", "content_hash"],
                with_vectors=False,
            )
            for point in points:
                hashes[point.payload["doc_id"]] = point.payload["content_hash"]
            if offset is None:
                return hashes

    def delete_doc(self, doc_id: str) -> None:
        self.client.delete(
            self.collection,
            Filter(must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]),
        )

    def delete_stale_chunks(self, doc_id: str, chunk_count: int) -> None:
        """Remove points of `doc_id` left over from a version with more chunks."""
        self.client.delete(
            self.collection,
            Filter(
                must=[
                    FieldCondition(key="doc_id", match=MatchValue(value=doc_id)),
                    FieldCondition(key="chunk_index", range=Range(gte=chunk_count)),
                ]
            ),
        )

    def upsert_chunks(self, chunks: Sequence[StoredChunk]) -> None:
        self.client.upsert(
            self.collection,
            [
                PointStruct(
                    id=chunk_id(c.doc_id, c.chunk_index),
                    vector={DENSE: c.dense, SPARSE: c.sparse},
                    payload=c.payload,
                )
                for c in chunks
            ],
        )

    def query_dense(
        self, vector: list[float], groups: Sequence[str], limit: int
    ) -> list[ScoredPoint]:
        return self._query(query=vector, using=DENSE, groups=groups, limit=limit)

    def query_sparse(
        self, vector: SparseVector, groups: Sequence[str], limit: int
    ) -> list[ScoredPoint]:
        return self._query(query=vector, using=SPARSE, groups=groups, limit=limit)

    def query_hybrid(
        self,
        dense: list[float],
        sparse: SparseVector,
        groups: Sequence[str],
        prefetch_limit: int,
        limit: int,
    ) -> list[ScoredPoint]:
        """Reciprocal rank fusion of the dense and sparse top `prefetch_limit` lists."""
        group_filter = _group_filter(groups)
        return self.client.query_points(
            self.collection,
            prefetch=[
                Prefetch(query=dense, using=DENSE, filter=group_filter, limit=prefetch_limit),
                Prefetch(query=sparse, using=SPARSE, filter=group_filter, limit=prefetch_limit),
            ],
            query=FusionQuery(fusion=Fusion.RRF),
            query_filter=group_filter,
            limit=limit,
            with_payload=True,
        ).points

    def _query(self, query, using: str, groups: Sequence[str], limit: int) -> list[ScoredPoint]:
        return self.client.query_points(
            self.collection,
            query=query,
            using=using,
            query_filter=_group_filter(groups),
            limit=limit,
            with_payload=True,
        ).points


def _group_filter(groups: Sequence[str]) -> Filter:
    return Filter(must=[FieldCondition(key="allowed_groups", match=MatchAny(any=list(groups)))])
