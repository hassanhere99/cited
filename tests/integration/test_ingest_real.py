import os
import shutil
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from cited.config import Settings
from cited.ingest.pipeline import ingest
from cited.retrieval.embed import FastEmbedDense, FastEmbedSparse
from cited.retrieval.rerank import FastEmbedReranker
from cited.retrieval.search import Searcher
from cited.retrieval.store import DENSE, SPARSE, ChunkStore

pytestmark = pytest.mark.integration

CORPUS = Path(__file__).parents[2] / "corpus" / "posthog-handbook"
FILES = ["company/merch-store.md", "company/kudos.md", "company/security.md"]


@pytest.fixture(scope="module")
def settings() -> Settings:
    return Settings(
        qdrant_url=os.environ.get("QDRANT_URL", "http://localhost:6333"),
        collection=f"it-{uuid.uuid4().hex[:8]}",
        model_cache_dir=os.environ.get("MODEL_CACHE_DIR"),
    )


@pytest.fixture(scope="module")
def store(settings: Settings, tmp_path_factory: pytest.TempPathFactory) -> Iterator[ChunkStore]:
    root = tmp_path_factory.mktemp("corpus")
    for name in FILES:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(CORPUS / name, root / name)
    store = ChunkStore(QdrantClient(url=settings.qdrant_url), settings.collection)
    dense = FastEmbedDense(settings.dense_model, settings.model_cache_dir)
    sparse = FastEmbedSparse(settings.sparse_model, settings.model_cache_dir)
    report = ingest(root, store, dense, sparse, prune=False, settings=settings)
    assert report.added == len(FILES)
    yield store
    store.client.delete_collection(settings.collection)


def top_source(store: ChunkStore, **query) -> str:
    result = store.client.query_points(store.collection, limit=1, with_payload=True, **query)
    return result.points[0].payload["source_path"]


def test_dense_search_finds_the_relevant_document(store: ChunkStore, settings: Settings) -> None:
    dense = FastEmbedDense(settings.dense_model, settings.model_cache_dir)

    vector = dense.embed_query("how do we restock t-shirts and hoodies")

    assert top_source(store, query=vector, using=DENSE) == "company/merch-store.md"


def test_sparse_search_matches_exact_terms(store: ChunkStore, settings: Settings) -> None:
    sparse = FastEmbedSparse(settings.sparse_model, settings.model_cache_dir)

    vector = sparse.embed_query("Micromerch importer of record")

    assert top_source(store, query=vector, using=SPARSE) == "company/merch-store.md"


def test_hybrid_rerank_puts_the_answer_document_in_the_top_three(
    store: ChunkStore, settings: Settings
) -> None:
    searcher = Searcher(
        store,
        FastEmbedDense(settings.dense_model, settings.model_cache_dir),
        FastEmbedSparse(settings.sparse_model, settings.model_cache_dir),
        FastEmbedReranker(settings.reranker_model, settings.model_cache_dir),
        settings,
    )

    hits = searcher.search("how do we restock t-shirts and hoodies", ["all"])

    assert "company/merch-store.md" in [h.source_path for h in hits[:3]]
