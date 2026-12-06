from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import StrEnum

from qdrant_client.models import ScoredPoint

from cited.config import Settings
from cited.retrieval.embed import DenseEmbedder, SparseEmbedder, contextual_text
from cited.retrieval.limiter import ConcurrencyLimiter
from cited.retrieval.rerank import Reranker
from cited.retrieval.store import ChunkStore


class SearchMode(StrEnum):
    DENSE = "dense"
    BM25 = "bm25"
    HYBRID = "hybrid"
    HYBRID_RERANK = "hybrid_rerank"


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    score: float
    doc_id: str
    source_path: str
    title: str
    url: str | None
    heading_path: list[str]
    page: int | None
    text: str


class Searcher:
    def __init__(
        self,
        store: ChunkStore,
        dense: DenseEmbedder,
        sparse: SparseEmbedder,
        reranker: Reranker,
        settings: Settings,
    ) -> None:
        self._store = store
        self._dense = dense
        self._sparse = sparse
        self._reranker = reranker
        self._candidate_k = settings.candidate_k
        self._top_k = settings.top_k
        self._limiter = ConcurrencyLimiter(
            settings.max_concurrent_requests, settings.queue_timeout_s
        )

    def search(
        self,
        query: str,
        groups: Sequence[str],
        mode: SearchMode = SearchMode.HYBRID_RERANK,
        top_k: int | None = None,
    ) -> list[Hit]:
        """Embedding and reranking are CPU-bound, so concurrent searches are capped."""
        with self._limiter.slot():
            return self._search(query, groups, mode, top_k)

    def _search(
        self, query: str, groups: Sequence[str], mode: SearchMode, top_k: int | None
    ) -> list[Hit]:
        top_k = top_k or self._top_k
        match mode:
            case SearchMode.DENSE:
                points = self._store.query_dense(self._dense.embed_query(query), groups, top_k)
            case SearchMode.BM25:
                points = self._store.query_sparse(self._sparse.embed_query(query), groups, top_k)
            case SearchMode.HYBRID:
                points = self._hybrid(query, groups, top_k)
            case SearchMode.HYBRID_RERANK:
                candidates = [_to_hit(p) for p in self._hybrid(query, groups, self._candidate_k)]
                return self._rerank(query, candidates)[:top_k]
        return [_to_hit(p) for p in points]

    def _hybrid(self, query: str, groups: Sequence[str], limit: int) -> list[ScoredPoint]:
        return self._store.query_hybrid(
            self._dense.embed_query(query),
            self._sparse.embed_query(query),
            groups,
            prefetch_limit=self._candidate_k,
            limit=limit,
        )

    def _rerank(self, query: str, candidates: list[Hit]) -> list[Hit]:
        if not candidates:
            return []
        texts = [contextual_text(h.title, h.heading_path, h.text) for h in candidates]
        scores = self._reranker.rerank(query, texts)
        ranked = sorted(zip(scores, candidates, strict=True), key=lambda pair: -pair[0])
        return [replace(hit, score=score) for score, hit in ranked]


def _to_hit(point: ScoredPoint) -> Hit:
    payload = point.payload
    return Hit(
        chunk_id=str(point.id),
        score=point.score,
        doc_id=payload["doc_id"],
        source_path=payload["source_path"],
        title=payload["title"],
        url=payload["url"],
        heading_path=payload["heading_path"],
        page=payload["page"],
        text=payload["text"],
    )
