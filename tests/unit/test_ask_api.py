import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from cited.config import Settings
from cited.main import create_app
from cited.retrieval.store import ChunkStore
from tests.fakes import FakeDenseEmbedder, FakeLLM, FakeReranker, FakeSparseEmbedder
from tests.unit.test_answer import DUE, EXPENSES, QUESTION, chunk, sentence, tool_output


def build_client(llm: FakeLLM | None, min_score: float = 0.5) -> TestClient:
    qdrant = QdrantClient(":memory:")
    store = ChunkStore(qdrant, "chunks")
    store.ensure_collection(FakeDenseEmbedder.dim)
    store.upsert_chunks([chunk("d1", "finance/expenses.md", "Expenses", EXPENSES, ["all"])])
    settings = Settings(min_rerank_score=min_score, anthropic_api_key=None, allow_anonymous=True)
    app = create_app(
        settings, qdrant, FakeDenseEmbedder(), FakeSparseEmbedder(), FakeReranker(), llm
    )
    return TestClient(app)


def test_ask_returns_the_answer_contract() -> None:
    llm = FakeLLM(
        tool_output(sentence("Day five.", DUE), sentence("Bogus.", ("S1", "this text is invented")))
    )

    with build_client(llm) as client:
        response = client.post("/ask", json={"question": QUESTION})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Day five. [1]"
    assert body["abstained"] is False
    assert body["abstain_reason"] is None
    assert body["citations"] == [
        {
            "n": 1,
            "title": "Expenses",
            "source_path": "finance/expenses.md",
            "url": "https://example.com/d1",
            "heading_path": ["Policy"],
            "page": None,
            "quote": "due on the fifth business day",
            "chunk_id": body["citations"][0]["chunk_id"],
        }
    ]
    assert body["dropped_sentences"] == [{"text": "Bogus.", "reasons": ["quote_not_found"]}]
    assert body["request_id"]
    assert set(body["timings_ms"]) == {"retrieve", "generate", "verify"}


def test_ask_reports_abstention() -> None:
    llm = FakeLLM(tool_output())

    with build_client(llm, min_score=0.99) as client:
        body = client.post("/ask", json={"question": QUESTION}).json()

    assert body["abstained"] is True
    assert body["abstain_reason"] == "low_retrieval_score"
    assert body["answer"] is None
    assert body["citations"] == []
    assert llm.calls == []


def test_ask_without_api_key_is_503_and_search_still_works() -> None:
    with build_client(None) as client:
        ask = client.post("/ask", json={"question": QUESTION})
        search = client.post("/search", json={"query": QUESTION})

    assert ask.status_code == 503
    assert ask.json()["error"] == "llm_unavailable"
    assert "ANTHROPIC_API_KEY" in ask.json()["detail"]
    assert search.status_code == 200
    assert search.json()["hits"]


@pytest.mark.parametrize(
    "body", [{}, {"question": ""}, {"question": "   "}, {"question": "x" * 1001}]
)
def test_ask_rejects_invalid_bodies(body: dict) -> None:
    with build_client(FakeLLM(tool_output())) as client:
        assert client.post("/ask", json=body).status_code == 422


def test_question_is_stripped_before_answering() -> None:
    llm = FakeLLM(tool_output(sentence("Day five.", DUE)))

    with build_client(llm) as client:
        assert client.post("/ask", json={"question": f"  {QUESTION}  "}).status_code == 200

    assert f"<question>\n{QUESTION}\n</question>" in llm.calls[0][1]
