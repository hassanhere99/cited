from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel, StringConstraints

from cited.api.deps import get_answerer, get_groups, get_request_id
from cited.generation.answer import Answerer, Citation, DroppedSentence

router = APIRouter()


class AskRequest(BaseModel):
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)
    ]


class AskResponse(BaseModel):
    answer: str | None
    citations: list[Citation]
    abstained: bool
    abstain_reason: str | None
    dropped_sentences: list[DroppedSentence]
    request_id: str
    timings_ms: dict[str, float]


@router.post("/ask")
def ask(
    body: AskRequest,
    answerer: Annotated[Answerer, Depends(get_answerer)],
    groups: Annotated[list[str], Depends(get_groups)],
    request_id: Annotated[str, Depends(get_request_id)],
) -> AskResponse:
    result = answerer.answer(body.question, groups)
    return AskResponse(
        answer=result.answer,
        citations=result.citations,
        abstained=result.abstained,
        abstain_reason=result.abstain_reason,
        dropped_sentences=result.dropped_sentences,
        request_id=request_id,
        timings_ms=result.timings_ms,
    )
