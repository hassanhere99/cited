from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from cited.config import Settings
from cited.main import create_app
from cited.retrieval.store import ChunkStore


def client_for(qdrant: QdrantClient) -> TestClient:
    return TestClient(create_app(Settings(allow_anonymous=True), qdrant))


def test_readyz_is_503_when_collection_is_missing() -> None:
    response = client_for(QdrantClient(":memory:")).get("/readyz")

    assert response.status_code == 503


def test_readyz_is_200_once_collection_exists() -> None:
    qdrant = QdrantClient(":memory:")
    ChunkStore(qdrant, Settings().collection).ensure_collection(384)

    assert client_for(qdrant).get("/readyz").status_code == 200


def test_readyz_is_503_when_qdrant_is_unreachable() -> None:
    unreachable = QdrantClient(url="http://127.0.0.1:1", timeout=1)

    assert client_for(unreachable).get("/readyz").status_code == 503
