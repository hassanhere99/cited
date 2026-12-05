from fastapi import Request

from cited.retrieval.search import Searcher


def get_searcher(request: Request) -> Searcher:
    return request.app.state.searcher


def get_groups() -> list[str]:
    """Groups the caller may read. Replaced by API-key lookup when auth lands."""
    return ["all"]
