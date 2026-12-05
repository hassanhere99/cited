import structlog
from fastapi import FastAPI, Response, status
from qdrant_client import QdrantClient

from cited.config import Settings
from cited.logging import configure_logging
from cited.retrieval.store import ChunkStore

log = structlog.get_logger()


def create_app(settings: Settings | None = None, qdrant: QdrantClient | None = None) -> FastAPI:
    settings = settings or Settings()
    configure_logging(settings.log_level)

    app = FastAPI(title="cited")
    app.state.settings = settings
    app.state.store = ChunkStore(
        qdrant or QdrantClient(url=settings.qdrant_url), settings.collection
    )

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
