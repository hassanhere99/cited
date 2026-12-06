import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from cited.config import Settings
from cited.main import create_app
from cited.retrieval.store import ChunkStore, StoredChunk
from tests.fakes import FakeDenseEmbedder, FakeReranker, FakeSparseEmbedder


@pytest.fixture
def client():
    qdrant = QdrantClient(":memory:")
    store = ChunkStore(qdrant, "chunks")
    store.ensure_collection(FakeDenseEmbedder.dim)
    text = "expense reports are due monthly"
    store.upsert_chunks(
        [
            StoredChunk(
                doc_id="d1",
                chunk_index=0,
                payload={
                    "doc_id": "d1",
                    "source_path": "finance/expenses.md",
                    "title": "Expenses",
                    "url": "https://example.com/expenses",
                    "heading_path": ["Policy"],
                    "chunk_index": 0,
                    "text": text,
                    "page": None,
                    "content_hash": "h",
                    "allowed_groups": ["all"],
                },
                dense=FakeDenseEmbedder().embed_query(text),
                sparse=FakeSparseEmbedder().embed_query(text),
            )
        ]
    )
    app = create_app(
        Settings(allow_anonymous=True),
        qdrant,
        FakeDenseEmbedder(),
        FakeSparseEmbedder(),
        FakeReranker(),
    )
    with TestClient(app) as client:
        yield client


def test_search_returns_hits_and_timings(client: TestClient) -> None:
    response = client.post("/search", json={"query": "when are expense reports due"})

    assert response.status_code == 200
    body = response.json()
    (hit,) = body["hits"]
    assert hit["source_path"] == "finance/expenses.md"
    assert hit["url"] == "https://example.com/expenses"
    assert hit["heading_path"] == ["Policy"]
    assert hit["text"] == "expense reports are due monthly"
    assert body["timings_ms"]["search"] >= 0


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid", "hybrid_rerank"])
def test_search_accepts_every_mode(client: TestClient, mode: str) -> None:
    response = client.post("/search", json={"query": "expense reports", "mode": mode, "top_k": 3})

    assert response.status_code == 200
    assert len(response.json()["hits"]) == 1


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"query": ""},
        {"query": "   "},
        {"query": "x" * 1001},
        {"query": "ok", "top_k": 0},
        {"query": "ok", "top_k": 21},
        {"query": "ok", "mode": "semantic"},
    ],
)
def test_search_rejects_invalid_bodies(client: TestClient, body: dict) -> None:
    assert client.post("/search", json=body).status_code == 422


def test_query_is_stripped(client: TestClient) -> None:
    response = client.post("/search", json={"query": "  expense reports  "})

    assert response.status_code == 200
