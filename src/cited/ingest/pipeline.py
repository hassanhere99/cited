import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import structlog
from qdrant_client.models import SparseVector

from cited.config import Settings
from cited.ingest.chunker import Chunk, ChunkConfig, chunk_pages
from cited.ingest.loaders import Document, discover, load_document
from cited.retrieval.embed import DenseEmbedder, SparseEmbedder
from cited.retrieval.store import ChunkStore, StoredChunk

log = structlog.get_logger()


@dataclass
class IngestReport:
    added: int = 0
    updated: int = 0
    skipped: int = 0
    deleted: int = 0
    chunks: int = 0


def ingest(
    root: Path,
    store: ChunkStore,
    dense: DenseEmbedder,
    sparse: SparseEmbedder,
    prune: bool,
    settings: Settings,
) -> IngestReport:
    store.ensure_collection(dense.dim)
    existing = store.existing_hashes()
    config = ChunkConfig(
        settings.chunk_max_words, settings.chunk_target_words, settings.chunk_min_words
    )
    fingerprint = _fingerprint(settings)
    report = IngestReport()
    seen: set[str] = set()
    for path in discover(root):
        doc = load_document(path, root, settings.url_base)
        content_hash = hashlib.sha256(f"{doc.content_hash}:{fingerprint}".encode()).hexdigest()
        seen.add(doc.doc_id)
        if existing.get(doc.doc_id) == content_hash:
            report.skipped += 1
            continue
        chunks = chunk_pages(doc.pages, config)
        if not chunks:
            log.warning("empty_document", source_path=doc.source_path)
            if doc.doc_id in existing:
                store.delete_doc(doc.doc_id)
                report.deleted += 1
            else:
                report.skipped += 1
            continue
        stored = _embed(doc, content_hash, chunks, dense, sparse, settings.embed_batch_size)
        store.upsert_chunks(stored)
        if doc.doc_id in existing:
            store.delete_stale_chunks(doc.doc_id, len(stored))
            report.updated += 1
        else:
            report.added += 1
        report.chunks += len(stored)
        log.info("ingested", source_path=doc.source_path, chunks=len(stored))
    if prune:
        for doc_id in existing.keys() - seen:
            store.delete_doc(doc_id)
            report.deleted += 1
            log.info("pruned", doc_id=doc_id)
    return report


def _embed(
    doc: Document,
    content_hash: str,
    chunks: Sequence[Chunk],
    dense: DenseEmbedder,
    sparse: SparseEmbedder,
    batch_size: int,
) -> list[StoredChunk]:
    texts = [_contextual_text(doc.title, chunk) for chunk in chunks]
    dense_vectors: list[list[float]] = []
    sparse_vectors: list[SparseVector] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        dense_vectors += dense.embed_documents(batch)
        sparse_vectors += sparse.embed_documents(batch)
    return [
        StoredChunk(
            doc_id=doc.doc_id,
            chunk_index=index,
            payload={
                "doc_id": doc.doc_id,
                "source_path": doc.source_path,
                "title": doc.title,
                "url": doc.url,
                "heading_path": list(chunk.heading_path),
                "chunk_index": index,
                "text": chunk.text,
                "page": chunk.page,
                "content_hash": content_hash,
                "allowed_groups": doc.allowed_groups,
            },
            dense=dense_vectors[index],
            sparse=sparse_vectors[index],
        )
        for index, chunk in enumerate(chunks)
    ]


def _contextual_text(title: str, chunk: Chunk) -> str:
    return f"{title}\n{' > '.join(chunk.heading_path)}\n\n{chunk.text}"


def _fingerprint(settings: Settings) -> str:
    """Settings that change what is stored for an unchanged file."""
    parts = (
        settings.chunk_max_words,
        settings.chunk_target_words,
        settings.chunk_min_words,
        settings.url_base,
        settings.dense_model,
        settings.sparse_model,
    )
    return hashlib.sha256(repr(parts).encode()).hexdigest()
