from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Response, status
from qdrant_client import QdrantClient

from cited.api.ask import router as ask_router
from cited.api.auth import build_keyring
from cited.api.demo import router as demo_router
from cited.api.demo import static_files
from cited.api.errors import register_exception_handlers
from cited.api.middleware import RequestContextMiddleware
from cited.api.search import router as search_router
from cited.config import Settings
from cited.generation.answer import Answerer
from cited.generation.llm import LLM, AnthropicLLM
from cited.logging import configure_logging
from cited.retrieval.embed import DenseEmbedder, FastEmbedDense, FastEmbedSparse, SparseEmbedder
from cited.retrieval.rerank import FastEmbedReranker, Reranker
from cited.retrieval.search import Searcher
from cited.retrieval.store import ChunkStore, connect

log = structlog.get_logger()


def create_app(
    settings: Settings | None = None,
    qdrant: QdrantClient | None = None,
    dense: DenseEmbedder | None = None,
    sparse: SparseEmbedder | None = None,
    reranker: Reranker | None = None,
    llm: LLM | None = None,
) -> FastAPI:
    """Models are loaded at startup unless injected (tests inject fakes)."""
    settings = settings or Settings()
    configure_logging(settings.log_level)
    keyring = build_keyring(settings)
    store = ChunkStore(qdrant or connect(settings), settings.collection)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        searcher = Searcher(
            store,
            dense
            or FastEmbedDense(
                settings.dense_model, settings.model_cache_dir, settings.onnx_threads
            ),
            sparse
            or FastEmbedSparse(
                settings.sparse_model, settings.model_cache_dir, settings.onnx_threads
            ),
            reranker
            or FastEmbedReranker(
                settings.reranker_model, settings.model_cache_dir, settings.onnx_threads
            ),
            settings,
        )
        answer_llm = llm or (AnthropicLLM(settings) if settings.anthropic_api_key else None)
        if answer_llm is None:
            log.warning("anthropic_api_key_missing", detail="/ask will return 503")
        else:
            app.state.answerer = Answerer(searcher, answer_llm, settings)
        app.state.searcher = searcher
        yield

    docs = (
        {} if settings.expose_docs else {"docs_url": None, "redoc_url": None, "openapi_url": None}
    )
    app = FastAPI(title="cited", lifespan=lifespan, **docs)
    app.add_middleware(RequestContextMiddleware)
    register_exception_handlers(app)
    app.state.settings = settings
    app.state.keyring = keyring
    app.state.store = store
    app.state.answerer = None
    app.include_router(search_router)
    app.include_router(ask_router)
    app.include_router(demo_router)
    app.mount("/static", static_files, name="static")

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz(response: Response) -> dict[str, str]:
        try:
            ready = app.state.store.collection_exists()
        except Exception:
            log.warning("readyz_qdrant_unreachable", exc_info=True)
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
            return {"status": "qdrant unreachable"}
        if not ready:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
            return {"status": "collection missing"}
        return {"status": "ok"}

    return app
