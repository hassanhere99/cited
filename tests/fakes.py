import hashlib
import re
from collections.abc import Sequence

from qdrant_client.models import SparseVector

from cited.retrieval.store import DENSE_SIZE

TOKEN_RE = re.compile(r"\w+")


def _hash(token: str) -> int:
    return int.from_bytes(hashlib.md5(token.encode()).digest()[:8], "big")


class FakeDenseEmbedder:
    """Bag-of-words hashed into DENSE_SIZE buckets, L2-normalised."""

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * DENSE_SIZE
        for token in TOKEN_RE.findall(text.lower()):
            vector[_hash(token) % DENSE_SIZE] += 1.0
        norm = sum(v * v for v in vector) ** 0.5 or 1.0
        return [v / norm for v in vector]


class FakeSparseEmbedder:
    """Term frequencies keyed by a 31-bit token hash."""

    def embed_documents(self, texts: Sequence[str]) -> list[SparseVector]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text: str) -> SparseVector:
        counts: dict[int, float] = {}
        for token in TOKEN_RE.findall(text.lower()):
            index = _hash(token) % 2**31
            counts[index] = counts.get(index, 0.0) + 1.0
        return SparseVector(indices=list(counts), values=list(counts.values()))
