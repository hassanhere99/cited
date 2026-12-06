import uuid

from fastapi import HTTPException, Request, status

from cited.generation.answer import Answerer
from cited.retrieval.search import Searcher


def get_searcher(request: Request) -> Searcher:
    return request.app.state.searcher


def get_answerer(request: Request) -> Answerer:
    answerer = request.app.state.answerer
    if answerer is None:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Answering is unavailable: ANTHROPIC_API_KEY is not configured.",
        )
    return answerer


def get_groups() -> list[str]:
    """Groups the caller may read. Replaced by API-key lookup when auth lands."""
    return ["all"]


def get_request_id() -> str:
    """Replaced by the request-id middleware when it lands."""
    return uuid.uuid4().hex
