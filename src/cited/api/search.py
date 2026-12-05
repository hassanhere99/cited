import time
from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field, StringConstraints

from cited.api.deps import get_groups, get_searcher
from cited.retrieval.search import Hit, Searcher, SearchMode

router = APIRouter()


class SearchRequest(BaseModel):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
    top_k: int | None = Field(default=None, ge=1, le=20)
    mode: SearchMode = SearchMode.HYBRID_RERANK


class SearchResponse(BaseModel):
    hits: list[Hit]
    timings_ms: dict[str, float]


@router.post("/search")
def search(
    body: SearchRequest,
    searcher: Annotated[Searcher, Depends(get_searcher)],
    groups: Annotated[list[str], Depends(get_groups)],
) -> SearchResponse:
    # A sync endpoint: FastAPI runs it in a threadpool, which keeps the CPU-bound
    # model calls off the event loop without hand-rolled run_in_executor.
    start = time.perf_counter()
    hits = searcher.search(body.query, groups, body.mode, body.top_k)
    return SearchResponse(
        hits=hits, timings_ms={"search": round((time.perf_counter() - start) * 1000, 1)}
    )
