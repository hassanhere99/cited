from collections.abc import Sequence
from typing import Protocol


class Reranker(Protocol):
    def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
        """Relevance score of each text to the query, in input order; higher is better."""
        ...


class FastEmbedReranker:
    def __init__(
        self, model_name: str, cache_dir: str | None = None, threads: int | None = None
    ) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(model_name, cache_dir=cache_dir, threads=threads)

    def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
        return [float(score) for score in self._model.rerank(query, texts)]
