import json
import threading
from pathlib import Path

import anthropic
import httpx
import pytest
import structlog
from fastapi.testclient import TestClient
from pydantic import SecretStr
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from cited.api.auth import AuthConfigError, fingerprint
from cited.config import Settings
from cited.ingest.pipeline import ingest
from cited.main import create_app
from cited.retrieval.limiter import BusyError, ConcurrencyLimiter
from cited.retrieval.store import ChunkStore
from tests.fakes import FakeDenseEmbedder, FakeLLM, FakeReranker, FakeSparseEmbedder
from tests.unit.test_answer import sentence, tool_output

FIXTURES = Path(__file__).parent.parent / "fixtures" / "handbook"
KEYS = '{"key-staff": ["all"], "key-finance": ["finance"]}'
STAFF = {"X-API-Key": "key-staff"}
FINANCE = {"X-API-Key": "key-finance"}
BONUS = "when are bonuses processed"
BONUS_QUOTE = "Bonuses are processed together with the December salary run"
PAYROLL_SOURCE = "finance/payroll.md"


class BlockingReranker(FakeReranker):
    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()

    def rerank(self, query, texts):
        self.entered.set()
        assert self.release.wait(timeout=10)
        return super().rerank(query, texts)


def make_app(llm: FakeLLM | None = None, reranker=None, **overrides):
    qdrant = QdrantClient(":memory:")
    settings = Settings(
        api_keys=SecretStr(KEYS),
        chunk_min_words=5,
        min_rerank_score=0.1,
        **overrides,
    )
    ingest(
        FIXTURES,
        ChunkStore(qdrant, settings.collection),
        FakeDenseEmbedder(),
        FakeSparseEmbedder(),
        False,
        settings,
    )
    return create_app(
        settings, qdrant, FakeDenseEmbedder(), FakeSparseEmbedder(), reranker or FakeReranker(), llm
    )


@pytest.fixture
def client() -> TestClient:
    with TestClient(make_app(FakeLLM(tool_output()))) as client:
        yield client


def search_sources(client: TestClient, headers: dict, query: str = BONUS) -> set[str]:
    response = client.post("/search", json={"query": query}, headers=headers)
    assert response.status_code == 200
    return {hit["source_path"] for hit in response.json()["hits"]}


def test_missing_or_unknown_key_is_401(client: TestClient) -> None:
    for path, body in (("/search", {"query": BONUS}), ("/ask", {"question": BONUS})):
        for headers in ({}, {"X-API-Key": "wrong"}, {"X-API-Key": ""}):
            response = client.post(path, json=body, headers=headers)

            assert response.status_code == 401
            assert response.headers["www-authenticate"] == "ApiKey"
            assert response.json()["error"] == "unauthorized"
            assert response.json()["request_id"] == response.headers["x-request-id"]


def test_public_endpoints_need_no_key(client: TestClient) -> None:
    assert client.get("/healthz").status_code == 200
    assert client.get("/readyz").status_code == 200


def test_auth_is_checked_before_the_body_is_validated(client: TestClient) -> None:
    assert client.post("/search", json={}).status_code == 401


def test_key_without_finance_never_sees_finance_documents(client: TestClient) -> None:
    sources = search_sources(client, STAFF)
    assert sources
    assert not any(s.startswith("finance/") for s in sources)

    for query in (BONUS, "annual budget envelope"):
        assert not any(s.startswith("finance/") for s in search_sources(client, STAFF, query))


def test_key_with_finance_sees_finance_documents(client: TestClient) -> None:
    assert {PAYROLL_SOURCE, "general/onboarding.md"} <= search_sources(
        client, FINANCE, "payroll onboarding laptop salaries"
    )


def test_ask_never_shows_the_llm_documents_the_key_may_not_read() -> None:
    llm = FakeLLM(tool_output(sentence("Bonuses come with the December run.", ("S1", BONUS_QUOTE))))
    with TestClient(make_app(llm)) as client:
        staff = client.post("/ask", json={"question": BONUS}, headers=STAFF).json()
        sent_to_llm_for_staff = [call[1] for call in llm.calls]
        finance = client.post("/ask", json={"question": BONUS}, headers=FINANCE).json()

    assert all("December salary run" not in prompt for prompt in sent_to_llm_for_staff)
    assert staff["citations"] == []
    assert "December salary run" in llm.calls[-1][1]
    assert [c["source_path"] for c in finance["citations"]] == [PAYROLL_SOURCE]


def test_validation_errors_use_the_common_shape_and_keep_pydantic_detail(
    client: TestClient,
) -> None:
    response = client.post("/search", json={"query": ""}, headers=STAFF)

    body = response.json()
    assert response.status_code == 422
    assert body["error"] == "validation_error"
    assert body["request_id"] == response.headers["x-request-id"]
    assert body["detail"][0]["loc"] == ["body", "query"]


def test_unknown_route_uses_the_common_shape(client: TestClient) -> None:
    response = client.get("/nope")

    assert response.status_code == 404
    assert response.json()["error"] == "not_found"


@pytest.mark.parametrize(
    "exc",
    [
        ResponseHandlingException(httpx.ConnectError("refused")),
        UnexpectedResponse(
            404, "Not Found", b"Collection `chunks` doesn't exist!", httpx.Headers()
        ),
    ],
)
def test_qdrant_failures_are_503_index_unavailable(
    exc: Exception, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = make_app()

    def fail(*args, **kwargs):
        raise exc

    monkeypatch.setattr(app.state.store.client, "query_points", fail)

    with TestClient(app) as client:
        response = client.post("/search", json={"query": BONUS}, headers=STAFF)

    assert response.status_code == 503
    assert response.json()["error"] == "index_unavailable"


def llm_error(cls: type[anthropic.APIError], status: int | None = None, headers=None):
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    if cls is anthropic.APITimeoutError:
        return cls(request=request)
    if cls is anthropic.APIConnectionError:
        return cls(request=request)
    response = httpx.Response(status, headers=headers or {}, request=request)
    return cls("boom", response=response, body=None)


@pytest.mark.parametrize(
    "exc",
    [
        llm_error(anthropic.APITimeoutError),
        llm_error(anthropic.APIConnectionError),
        llm_error(anthropic.InternalServerError, 500),
    ],
)
def test_llm_failures_are_503_llm_unavailable(exc: Exception) -> None:
    with TestClient(make_app(FakeLLM(exc))) as client:
        response = client.post("/ask", json={"question": BONUS}, headers=FINANCE)

    assert response.status_code == 503
    assert response.json()["error"] == "llm_unavailable"
    assert "retry-after" not in response.headers


def test_llm_rate_limit_is_503_with_retry_after() -> None:
    exc = llm_error(anthropic.RateLimitError, 429, {"retry-after": "17"})

    with TestClient(make_app(FakeLLM(exc))) as client:
        response = client.post("/ask", json={"question": BONUS}, headers=FINANCE)

    assert response.status_code == 503
    assert response.json()["error"] == "llm_unavailable"
    assert response.headers["retry-after"] == "17"


def test_unexpected_errors_are_500_without_leaking_the_traceback(capsys) -> None:
    app = make_app(FakeLLM(RuntimeError("secret internal detail")))
    client = TestClient(app, raise_server_exceptions=False)
    with client:
        response = client.post(
            "/ask", json={"question": BONUS}, headers={**FINANCE, "X-Request-ID": "req-500"}
        )

    assert response.status_code == 500
    assert response.json() == {"error": "internal", "request_id": "req-500"}
    assert response.headers["x-request-id"] == "req-500"
    assert "secret internal detail" not in response.text
    logged = capsys.readouterr().out
    assert "secret internal detail" in logged
    assert "Traceback" in logged


def test_request_id_is_generated_when_absent(client: TestClient) -> None:
    first = client.get("/healthz").headers["x-request-id"]
    second = client.get("/healthz").headers["x-request-id"]

    assert first != second
    assert len(first) == 36


def test_good_incoming_request_id_is_echoed_and_reaches_the_body(client: TestClient) -> None:
    response = client.post(
        "/ask", json={"question": BONUS}, headers={**FINANCE, "X-Request-ID": "abc-123"}
    )

    assert response.headers["x-request-id"] == "abc-123"
    assert response.json()["request_id"] == "abc-123"


@pytest.mark.parametrize("bad", ["a" * 65, "has space", "semi;colon", "a_b", ""])
def test_bad_incoming_request_id_is_replaced(client: TestClient, bad: str) -> None:
    response = client.get("/healthz", headers={"X-Request-ID": bad})

    assert response.headers["x-request-id"] != bad
    assert len(response.headers["x-request-id"]) == 36


def test_access_log_has_one_line_per_request_with_key_fingerprint(capsys) -> None:
    structlog.contextvars.clear_contextvars()
    with TestClient(make_app()) as client:
        capsys.readouterr()
        client.post("/search", json={"query": BONUS}, headers={**FINANCE, "X-Request-ID": "log-1"})
        client.get("/healthz")
        client.post("/search", json={"query": BONUS}, headers={"X-API-Key": "wrong"})

    lines = [line for line in capsys.readouterr().out.splitlines() if '"event": "request"' in line]
    search, health, denied = (json.loads(line) for line in lines)
    assert search["request_id"] == "log-1"
    assert (search["method"], search["path"], search["status"]) == ("POST", "/search", 200)
    assert search["key"] == fingerprint("key-finance")
    assert search["duration_ms"] >= 0
    assert health["key"] is None
    assert denied["status"] == 401
    assert denied["key"] is None
    assert "key-finance" not in "".join(lines)
    assert "wrong" not in "".join(lines)


def test_second_request_is_503_busy_while_the_only_slot_is_taken() -> None:
    reranker = BlockingReranker()
    app = make_app(reranker=reranker, max_concurrent_requests=1, queue_timeout_s=0.2)
    results: list[int] = []

    with TestClient(app) as client:
        first = threading.Thread(
            target=lambda: results.append(
                client.post("/search", json={"query": BONUS}, headers=FINANCE).status_code
            )
        )
        first.start()
        assert reranker.entered.wait(timeout=10)

        busy = client.post("/search", json={"query": BONUS}, headers=FINANCE)
        reranker.release.set()
        first.join(timeout=10)
        after = client.post("/search", json={"query": BONUS}, headers=FINANCE)

    assert busy.status_code == 503
    assert busy.json()["error"] == "busy"
    assert results == [200]
    assert after.status_code == 200


def test_limiter_releases_its_slot_after_an_error() -> None:
    limiter = ConcurrencyLimiter(1, 0.05)

    with pytest.raises(RuntimeError), limiter.slot():
        raise RuntimeError

    with limiter.slot(), pytest.raises(BusyError), limiter.slot():
        pass


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
def test_docs_are_disabled_by_default(client: TestClient, path: str) -> None:
    assert client.get(path).status_code == 404


def test_docs_can_be_enabled() -> None:
    with TestClient(make_app(expose_docs=True)) as client:
        assert client.get("/docs").status_code == 200
        assert client.get("/openapi.json").status_code == 200


def test_app_refuses_to_start_without_keys_or_anonymous_opt_in() -> None:
    with pytest.raises(AuthConfigError):
        create_app(Settings(), QdrantClient(":memory:"))


def test_anonymous_mode_reads_the_all_group() -> None:
    app = create_app(
        Settings(allow_anonymous=True),
        QdrantClient(":memory:"),
        FakeDenseEmbedder(),
        FakeSparseEmbedder(),
        FakeReranker(),
    )
    ChunkStore(app.state.store.client, "chunks").ensure_collection(FakeDenseEmbedder.dim)
    ingest(
        FIXTURES,
        app.state.store,
        FakeDenseEmbedder(),
        FakeSparseEmbedder(),
        False,
        Settings(chunk_min_words=5),
    )

    with TestClient(app) as client:
        sources = search_sources(client, {})

    assert sources == {"general/onboarding.md"}
