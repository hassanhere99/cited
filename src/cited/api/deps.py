from typing import Annotated

from fastapi import Depends, Header, Request

from cited.api.auth import ANONYMOUS_FINGERPRINT, KeyRing, Principal
from cited.api.errors import ApiError
from cited.generation.answer import Answerer
from cited.retrieval.search import Searcher


def get_searcher(request: Request) -> Searcher:
    return request.app.state.searcher


def get_answerer(request: Request) -> Answerer:
    answerer = request.app.state.answerer
    if answerer is None:
        raise ApiError(503, "llm_unavailable", "ANTHROPIC_API_KEY is not configured.")
    return answerer


def get_request_id(request: Request) -> str:
    return request.state.request_id


def get_principal(request: Request, x_api_key: Annotated[str | None, Header()] = None) -> Principal:
    keyring: KeyRing | None = request.app.state.keyring
    if keyring is None:
        request.state.key_fingerprint = ANONYMOUS_FINGERPRINT
        return Principal(ANONYMOUS_FINGERPRINT, ["all"])
    principal = keyring.lookup(x_api_key) if x_api_key else None
    if principal is None:
        raise ApiError(
            401, "unauthorized", "Missing or invalid X-API-Key.", {"WWW-Authenticate": "ApiKey"}
        )
    request.state.key_fingerprint = principal.fingerprint
    return principal


def get_groups(principal: Annotated[Principal, Depends(get_principal)]) -> list[str]:
    return principal.groups
