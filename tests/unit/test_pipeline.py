from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from cited.config import Settings
from cited.ingest.pipeline import IngestReport, ingest
from cited.retrieval.store import DENSE, ChunkStore, CollectionMismatchError, chunk_id
from tests.fakes import FakeDenseEmbedder, FakeSparseEmbedder

SETTINGS = Settings(
    chunk_max_words=60, chunk_target_words=40, chunk_min_words=5, embed_batch_size=2
)


def body(label: str, n: int = 30) -> str:
    return " ".join(f"{label}{i}" for i in range(n))


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    (tmp_path / "eng").mkdir()
    (tmp_path / "eng/a.md").write_text(f"---\ntitle: Alpha\n---\n# Intro\n\n{body('alpha')}\n")
    (tmp_path / "b.md").write_text(f"# Beta\n\n{body('beta')}\n\n## Part\n\n{body('betapart')}\n")
    return tmp_path


@pytest.fixture
def store() -> ChunkStore:
    return ChunkStore(QdrantClient(":memory:"), "chunks")


def run(root: Path, store: ChunkStore, prune: bool = False) -> IngestReport:
    return ingest(root, store, FakeDenseEmbedder(), FakeSparseEmbedder(), prune, SETTINGS)


def all_payloads(store: ChunkStore) -> list[dict]:
    points, _ = store.client.scroll("chunks", limit=100, with_payload=True)
    return [p.payload for p in points]


def test_first_run_adds_everything(corpus: Path, store: ChunkStore) -> None:
    report = run(corpus, store)

    assert (report.added, report.updated, report.skipped, report.deleted) == (2, 0, 0, 0)
    assert report.chunks == len(all_payloads(store)) == 3


def test_payload_matches_the_data_model(corpus: Path, store: ChunkStore) -> None:
    run(corpus, store)

    payload = next(p for p in all_payloads(store) if p["source_path"] == "eng/a.md")

    assert payload["title"] == "Alpha"
    assert payload["heading_path"] == ["Intro"]
    assert payload["text"] == body("alpha")
    assert payload["chunk_index"] == 0
    assert payload["allowed_groups"] == ["all"]
    assert payload["page"] is None
    assert payload["url"] is None
    assert len(payload["content_hash"]) == 64
    assert store.client.retrieve("chunks", [chunk_id(payload["doc_id"], 0)])


def test_vectors_embed_the_contextual_header_not_the_raw_text(
    corpus: Path, store: ChunkStore
) -> None:
    run(corpus, store)

    point = store.client.scroll(
        "chunks", scroll_filter=None, limit=1, with_vectors=True, with_payload=True
    )[0][0]
    expected = FakeDenseEmbedder().embed_documents(
        [
            f"{point.payload['title']}\n{' > '.join(point.payload['heading_path'])}\n\n"
            f"{point.payload['text']}"
        ]
    )[0]

    assert point.vector[DENSE] == pytest.approx(expected)


def test_second_run_skips_everything(corpus: Path, store: ChunkStore) -> None:
    run(corpus, store)

    report = run(corpus, store)

    assert report == IngestReport(skipped=2)
    assert len(all_payloads(store)) == 3


def test_modified_file_is_replaced_not_duplicated(corpus: Path, store: ChunkStore) -> None:
    run(corpus, store)
    (corpus / "b.md").write_text(f"# Beta\n\n{body('changed')}\n")

    report = run(corpus, store)

    assert (report.added, report.updated, report.skipped, report.chunks) == (0, 1, 1, 1)
    beta = [p for p in all_payloads(store) if p["source_path"] == "b.md"]
    assert [p["text"] for p in beta] == [body("changed")]


def test_deleted_file_is_kept_without_prune_and_removed_with_it(
    corpus: Path, store: ChunkStore
) -> None:
    run(corpus, store)
    (corpus / "b.md").unlink()

    kept = run(corpus, store)
    pruned = run(corpus, store, prune=True)

    assert kept.deleted == 0
    assert pruned == IngestReport(skipped=1, deleted=1)
    assert {p["source_path"] for p in all_payloads(store)} == {"eng/a.md"}


def test_new_file_is_added_on_later_run(corpus: Path, store: ChunkStore) -> None:
    run(corpus, store)
    (corpus / "c.md").write_text(f"# Gamma\n\n{body('gamma')}")

    report = run(corpus, store)

    assert (report.added, report.skipped) == (1, 2)


def test_document_that_becomes_empty_is_removed(corpus: Path, store: ChunkStore) -> None:
    run(corpus, store)
    (corpus / "b.md").write_text("---\ntitle: Beta\n---\n")

    report = run(corpus, store)

    assert report.deleted == 1
    assert {p["source_path"] for p in all_payloads(store)} == {"eng/a.md"}


def test_url_base_setting_populates_urls(corpus: Path, store: ChunkStore) -> None:
    settings = SETTINGS.model_copy(update={"url_base": "https://docs.test/hb"})

    ingest(corpus, store, FakeDenseEmbedder(), FakeSparseEmbedder(), False, settings)

    urls = {p["source_path"]: p["url"] for p in all_payloads(store)}
    assert urls["eng/a.md"] == "https://docs.test/hb/eng/a"


def test_changing_chunk_settings_reingests_unchanged_files(corpus: Path, store: ChunkStore) -> None:
    run(corpus, store)
    settings = SETTINGS.model_copy(update={"chunk_max_words": 500})

    report = ingest(corpus, store, FakeDenseEmbedder(), FakeSparseEmbedder(), False, settings)

    assert (report.updated, report.skipped) == (2, 0)


def test_changing_url_base_or_models_reingests(corpus: Path, store: ChunkStore) -> None:
    run(corpus, store)

    for change in ({"url_base": "https://x.test"}, {"dense_model": "other"}):
        settings = SETTINGS.model_copy(update=change)
        report = ingest(corpus, store, FakeDenseEmbedder(), FakeSparseEmbedder(), False, settings)
        assert report.updated == 2


def test_shrinking_document_leaves_exactly_the_new_chunks(
    tmp_path: Path, store: ChunkStore
) -> None:
    doc = tmp_path / "long.md"
    doc.write_text(
        "# T\n\n" + "\n\n".join(" ".join(f"p{i}w{j}." for j in range(30)) for i in range(6))
    )
    first = run(tmp_path, store)
    assert first.chunks > 2
    doc.write_text("# T\n\n" + body("short"))

    second = run(tmp_path, store)

    assert second.chunks == 1
    assert [p["chunk_index"] for p in all_payloads(store)] == [0]
    assert all_payloads(store)[0]["text"] == body("short")


def test_existing_collection_with_other_dense_size_is_rejected(corpus: Path) -> None:
    store = ChunkStore(QdrantClient(":memory:"), "chunks")
    store.ensure_collection(16)

    with pytest.raises(CollectionMismatchError, match="dense size 16"):
        run(corpus, store)
