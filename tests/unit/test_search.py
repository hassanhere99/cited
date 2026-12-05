import re
from collections.abc import Sequence

import pytest
from qdrant_client import QdrantClient

from cited.config import Settings
from cited.retrieval.search import Hit, Searcher, SearchMode
from cited.retrieval.store import ChunkStore, StoredChunk, chunk_id
from tests.fakes import FakeDenseEmbedder, FakeReranker, FakeSparseEmbedder

CONCEPTS = {"car": 0, "automobile": 0, "banana": 1, "invoice": 2}


class ConceptDense:
    """Synonyms share a dimension, so dense retrieval finds what exact matching cannot."""

    dim = 4

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        vector = [0.01, 0.0, 0.0, 0.0]
        for token in re.findall(r"\w+", text.lower()):
            if token in CONCEPTS:
                vector[CONCEPTS[token]] += 1.0
        return vector


class PreferTitle:
    """Scores texts by whether they contain `favoured`, ignoring the query."""

    def __init__(self, favoured: str) -> None:
        self.favoured = favoured

    def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
        return [1.0 if self.favoured in t else 0.0 for t in texts]


def add(
    store: ChunkStore,
    dense,
    sparse,
    name: str,
    text: str,
    groups: tuple[str, ...] = ("all",),
) -> None:
    store.upsert_chunks(
        [
            StoredChunk(
                doc_id=name,
                chunk_index=0,
                payload={
                    "doc_id": name,
                    "source_path": f"{name}.md",
                    "title": name,
                    "url": None,
                    "heading_path": ["Top"],
                    "chunk_index": 0,
                    "text": text,
                    "page": None,
                    "content_hash": "h",
                    "allowed_groups": list(groups),
                },
                dense=dense.embed_query(f"{name} {text}"),
                sparse=sparse.embed_query(f"{name} {text}"),
            )
        ]
    )


def build(dense, reranker=None, **settings) -> tuple[ChunkStore, Searcher]:
    store = ChunkStore(QdrantClient(":memory:"), "chunks")
    store.ensure_collection(dense.dim)
    sparse = FakeSparseEmbedder()
    return store, Searcher(store, dense, sparse, reranker or FakeReranker(), Settings(**settings))


def names(hits: list[Hit]) -> list[str]:
    return [h.doc_id for h in hits]


@pytest.fixture
def concept_store() -> tuple[ChunkStore, Searcher]:
    store, searcher = build(ConceptDense(), top_k=3)
    dense, sparse = ConceptDense(), FakeSparseEmbedder()
    add(store, dense, sparse, "dense_only", "car manual")
    add(store, dense, sparse, "both", "automobile loan")
    add(store, dense, sparse, "sparse_only", "automobile invoice invoice invoice")
    add(store, dense, sparse, "neither", "banana bread")
    return store, searcher


def test_dense_mode_matches_by_meaning(concept_store) -> None:
    _, searcher = concept_store

    hits = searcher.search("automobile", ["all"], SearchMode.DENSE, top_k=2)

    assert set(names(hits)) == {"dense_only", "both"}


def test_bm25_mode_matches_exact_terms_only(concept_store) -> None:
    _, searcher = concept_store

    hits = searcher.search("automobile", ["all"], SearchMode.BM25)

    assert set(names(hits)) == {"both", "sparse_only"}


def test_hybrid_merges_dense_and_sparse_candidates(concept_store) -> None:
    _, searcher = concept_store

    hits = searcher.search("automobile", ["all"], SearchMode.HYBRID)

    assert set(names(hits)[:3]) == {"both", "dense_only", "sparse_only"}


def test_hybrid_rerank_reorders_fusion_results() -> None:
    dense = ConceptDense()
    store, searcher = build(dense, PreferTitle("banana"), top_k=2)
    sparse = FakeSparseEmbedder()
    add(store, dense, sparse, "strong", "automobile automobile")
    add(store, dense, sparse, "weak", "automobile banana")

    fused = searcher.search("automobile", ["all"], SearchMode.HYBRID)
    reranked = searcher.search("automobile", ["all"], SearchMode.HYBRID_RERANK)

    assert names(fused)[0] == "strong"
    assert names(reranked) == ["weak", "strong"]
    assert [h.score for h in reranked] == [1.0, 0.0]


def test_hybrid_rerank_is_the_default_and_truncates_to_top_k() -> None:
    store, searcher = build(FakeDenseEmbedder(), top_k=2)
    dense, sparse = FakeDenseEmbedder(), FakeSparseEmbedder()
    for i in range(5):
        add(store, dense, sparse, f"doc{i}", f"shared words {'extra ' * i}")

    assert len(searcher.search("shared words", ["all"])) == 2
    assert len(searcher.search("shared words", ["all"], top_k=4)) == 4


def test_hit_carries_payload_and_chunk_id() -> None:
    dense = FakeDenseEmbedder()
    store, searcher = build(dense)
    add(store, dense, FakeSparseEmbedder(), "guide", "restock the shelves")

    (hit,) = searcher.search("restock", ["all"])

    assert hit.chunk_id == chunk_id("guide", 0)
    assert (hit.source_path, hit.title, hit.heading_path) == ("guide.md", "guide", ["Top"])
    assert (hit.url, hit.page, hit.text) == (None, None, "restock the shelves")


def test_reranker_sees_the_contextual_header() -> None:
    seen: list[str] = []

    class Spy:
        def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
            seen.extend(texts)
            return [0.0] * len(texts)

    dense = FakeDenseEmbedder()
    store, searcher = build(dense, Spy())
    add(store, dense, FakeSparseEmbedder(), "guide", "restock the shelves")

    searcher.search("restock", ["all"])

    assert seen == ["guide\nTop\n\nrestock the shelves"]


def test_no_candidates_returns_no_hits() -> None:
    _, searcher = build(FakeDenseEmbedder())

    assert searcher.search("anything", ["all"]) == []


@pytest.mark.parametrize("mode", list(SearchMode))
def test_a_group_the_caller_lacks_never_appears(mode: SearchMode) -> None:
    dense, sparse = FakeDenseEmbedder(), FakeSparseEmbedder()
    store, searcher = build(dense, top_k=10)
    add(store, dense, sparse, "secret", "salary bands", groups=("finance",))
    add(store, dense, sparse, "public", "salary bands overview")

    assert names(searcher.search("salary bands", ["all"], mode)) == ["public"]
    assert set(names(searcher.search("salary bands", ["all", "finance"], mode))) == {
        "secret",
        "public",
    }


def test_group_filter_applies_inside_prefetch_not_only_on_the_outer_query() -> None:
    """With one candidate per list, an unfiltered prefetch would fill it with the secret doc."""
    dense, sparse = FakeDenseEmbedder(), FakeSparseEmbedder()
    store, searcher = build(dense, candidate_k=1, top_k=5)
    add(store, dense, sparse, "secret", "salary bands salary bands", groups=("finance",))
    add(store, dense, sparse, "public", "salary bands overview of other things")

    assert names(searcher.search("salary bands", ["all"], SearchMode.HYBRID)) == ["public"]


def test_empty_group_list_matches_nothing() -> None:
    dense, sparse = FakeDenseEmbedder(), FakeSparseEmbedder()
    store, searcher = build(dense)
    add(store, dense, sparse, "public", "salary bands")

    assert searcher.search("salary", [], SearchMode.HYBRID) == []
