import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    Modifier,
    PayloadSchemaType,
    PointStruct,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

DENSE = "dense"
SPARSE = "bm25"
DENSE_SIZE = 384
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


class ChunkStore:
    def __init__(self, client: QdrantClient, collection: str) -> None:
        self.client = client
        self.collection = collection

    def collection_exists(self) -> bool:
        return self.client.collection_exists(self.collection)

    def ensure_collection(self) -> None:
        if self.collection_exists():
            return
        self.client.create_collection(
            self.collection,
            vectors_config={DENSE: VectorParams(size=DENSE_SIZE, distance=Distance.COSINE)},
            sparse_vectors_config={SPARSE: SparseVectorParams(modifier=Modifier.IDF)},
        )
        for field in ("doc_id", "allowed_groups"):
            self.client.create_payload_index(
                self.collection, field, field_schema=PayloadSchemaType.KEYWORD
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
