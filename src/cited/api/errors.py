from typing import Any

import anthropic
import structlog
from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from cited.retrieval.limiter import BusyError

log = structlog.get_logger()

DEFAULT_RETRY_AFTER_S = "30"
HTTP_ERROR_CODES = {404: "not_found", 405: "method_not_allowed"}


class ApiError(Exception):
    def __init__(
        self,
        status_code: int,
        error: str,
        detail: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self.error = error
        self.detail = detail
        self.headers = headers


def error_response(
    request: Request,
    status_code: int,
    error: str,
    detail: Any = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    request_id = request.state.request_id
    body: dict[str, Any] = {"error": error, "request_id": request_id}
    if detail is not None:
        body["detail"] = detail
    return JSONResponse(body, status_code, headers={"X-Request-ID": request_id, **(headers or {})})


def register_exception_handlers(app: FastAPI) -> None:
    app.add_exception_handler(ApiError, _api_error)
    app.add_exception_handler(StarletteHTTPException, _http_error)
    app.add_exception_handler(RequestValidationError, _validation_error)
    app.add_exception_handler(BusyError, _busy)
    app.add_exception_handler(ResponseHandlingException, _index_unavailable)
    app.add_exception_handler(UnexpectedResponse, _index_unavailable)
    app.add_exception_handler(anthropic.RateLimitError, _rate_limited)
    app.add_exception_handler(anthropic.APITimeoutError, _llm_unavailable)
    app.add_exception_handler(anthropic.APIConnectionError, _llm_unavailable)
    app.add_exception_handler(anthropic.InternalServerError, _llm_unavailable)
    app.add_exception_handler(Exception, _internal)


def _api_error(request: Request, exc: ApiError) -> JSONResponse:
    return error_response(request, exc.status_code, exc.error, exc.detail, exc.headers)


def _http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    error = HTTP_ERROR_CODES.get(exc.status_code, "http_error")
    return error_response(request, exc.status_code, error, exc.detail, exc.headers)


def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    return error_response(request, 422, "validation_error", jsonable_encoder(exc.errors()))


def _busy(request: Request, exc: BusyError) -> JSONResponse:
    return error_response(request, 503, "busy", "Too many requests in flight; retry shortly.")


def _index_unavailable(request: Request, exc: Exception) -> JSONResponse:
    log.warning("qdrant_error", request_id=request.state.request_id, exc_info=exc)
    return error_response(request, 503, "index_unavailable")


def _rate_limited(request: Request, exc: anthropic.RateLimitError) -> JSONResponse:
    log.warning("llm_rate_limited", request_id=request.state.request_id)
    retry_after = exc.response.headers.get("retry-after", DEFAULT_RETRY_AFTER_S)
    return error_response(request, 503, "llm_unavailable", headers={"Retry-After": retry_after})


def _llm_unavailable(request: Request, exc: Exception) -> JSONResponse:
    log.warning("llm_error", request_id=request.state.request_id, exc_info=exc)
    return error_response(request, 503, "llm_unavailable")


def _internal(request: Request, exc: Exception) -> JSONResponse:
    log.error("unhandled_exception", request_id=request.state.request_id, exc_info=exc)
    return error_response(request, 500, "internal")
