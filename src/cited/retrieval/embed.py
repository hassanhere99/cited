from collections.abc import Sequence
from typing import Protocol

from qdrant_client.models import SparseVector


def contextual_text(title: str, heading_path: Sequence[str], text: str) -> str:
    """The text that is embedded at ingest and reranked at query time."""
    return f"{title}\n{' > '.join(heading_path)}\n\n{text}"


class DenseEmbedder(Protocol):
    @property
    def dim(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class SparseEmbedder(Protocol):
    def embed_documents(self, texts: Sequence[str]) -> list[SparseVector]: ...

    def embed_query(self, text: str) -> SparseVector: ...


class FastEmbedDense:
    def __init__(
        self, model_name: str, cache_dir: str | None = None, threads: int | None = None
    ) -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name, cache_dir=cache_dir, threads=threads)

    @property
    def dim(self) -> int:
        return self._model.embedding_size

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()


class FastEmbedSparse:
    def __init__(
        self, model_name: str, cache_dir: str | None = None, threads: int | None = None
    ) -> None:
        from fastembed import SparseTextEmbedding

        self._model = SparseTextEmbedding(model_name, cache_dir=cache_dir, threads=threads)

    def embed_documents(self, texts: Sequence[str]) -> list[SparseVector]:
        return [_to_vector(e) for e in self._model.embed(texts)]

    def embed_query(self, text: str) -> SparseVector:
        return _to_vector(next(iter(self._model.query_embed(text))))


def _to_vector(embedding) -> SparseVector:
    return SparseVector(indices=embedding.indices.tolist(), values=embedding.values.tolist())
