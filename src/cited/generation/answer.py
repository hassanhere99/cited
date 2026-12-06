import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum

import structlog
from pydantic import BaseModel, ValidationError

from cited.config import Settings
from cited.generation.citations import CitationCheck, verify_citation
from cited.generation.llm import LLM, LLMOutputError
from cited.generation.prompt import ANSWER_TOOL, SYSTEM_PROMPT, build_user_message, source_id
from cited.retrieval.search import Hit, Searcher, SearchMode

log = structlog.get_logger()

NO_CITATIONS = "no_citations"


class AbstainReason(StrEnum):
    LOW_RETRIEVAL_SCORE = "low_retrieval_score"
    MALFORMED_LLM_OUTPUT = "malformed_llm_output"
    LLM_INSUFFICIENT_EVIDENCE = "llm_insufficient_evidence"
    NO_SUPPORTED_SENTENCES = "no_supported_sentences"


class _Citation(BaseModel):
    source: str
    quote: str


class _Sentence(BaseModel):
    text: str
    citations: list[_Citation]


class _ToolOutput(BaseModel):
    insufficient_evidence: bool
    sentences: list[_Sentence]


@dataclass(frozen=True)
class Citation:
    n: int
    title: str
    source_path: str
    url: str | None
    heading_path: list[str]
    page: int | None
    quote: str
    chunk_id: str


@dataclass(frozen=True)
class DroppedSentence:
    text: str
    reasons: list[str]


@dataclass(frozen=True)
class AnswerResult:
    answer: str | None
    citations: list[Citation]
    abstain_reason: AbstainReason | None
    dropped_sentences: list[DroppedSentence]
    timings_ms: dict[str, float]
    citations_produced: int = 0
    citations_valid: int = 0
    hits: list[Hit] = field(default_factory=list)

    @property
    def abstained(self) -> bool:
        return self.abstain_reason is not None


class Answerer:
    def __init__(self, searcher: Searcher, llm: LLM, settings: Settings) -> None:
        self._searcher = searcher
        self._llm = llm
        self._min_score = settings.min_rerank_score

    def answer(self, question: str, groups: Sequence[str]) -> AnswerResult:
        timings = {"retrieve": 0.0, "generate": 0.0, "verify": 0.0}

        start = time.perf_counter()
        hits = self._searcher.search(question, groups, SearchMode.HYBRID_RERANK)
        timings["retrieve"] = _elapsed_ms(start)
        if not hits or hits[0].score < self._min_score:
            return _abstain(AbstainReason.LOW_RETRIEVAL_SCORE, timings, hits)

        start = time.perf_counter()
        try:
            raw = self._llm.generate(SYSTEM_PROMPT, build_user_message(question, hits), ANSWER_TOOL)
            output = _ToolOutput.model_validate(raw)
        except (LLMOutputError, ValidationError):
            log.warning("malformed_llm_output", exc_info=True)
            return _abstain(AbstainReason.MALFORMED_LLM_OUTPUT, timings, hits)
        finally:
            timings["generate"] = _elapsed_ms(start)
        if output.insufficient_evidence:
            return _abstain(AbstainReason.LLM_INSUFFICIENT_EVIDENCE, timings, hits)

        start = time.perf_counter()
        result = _verify(output, hits, timings)
        timings["verify"] = _elapsed_ms(start)
        return result


def _verify(output: _ToolOutput, hits: list[Hit], timings: dict[str, float]) -> AnswerResult:
    sources = {source_id(i): hit.text for i, hit in enumerate(hits)}
    by_source = {source_id(i): hit for i, hit in enumerate(hits)}
    numbers: dict[str, int] = {}
    citations: list[Citation] = []
    parts: list[str] = []
    dropped: list[DroppedSentence] = []
    produced = valid_count = 0

    for sentence in output.sentences:
        checks = [verify_citation(c.source, c.quote, sources) for c in sentence.citations]
        produced += len(checks)
        valid = [c for c in checks if c.valid]
        valid_count += len(valid)
        if not valid:
            dropped.append(DroppedSentence(sentence.text, _drop_reasons(checks)))
            continue
        markers = []
        for check in valid:
            hit = by_source[check.source]
            if hit.chunk_id not in numbers:
                numbers[hit.chunk_id] = len(numbers) + 1
                citations.append(_to_citation(numbers[hit.chunk_id], hit, check.quote))
            marker = f"[{numbers[hit.chunk_id]}]"
            if marker not in markers:
                markers.append(marker)
        parts.append(f"{sentence.text} {''.join(markers)}")

    if not parts:
        return _abstain(AbstainReason.NO_SUPPORTED_SENTENCES, timings, hits, dropped, produced)
    answer = " ".join(parts)
    return AnswerResult(answer, citations, None, dropped, timings, produced, valid_count, hits)


def _drop_reasons(checks: list[CitationCheck]) -> list[str]:
    return [c.reason.value for c in checks] or [NO_CITATIONS]


def _to_citation(n: int, hit: Hit, quote: str) -> Citation:
    return Citation(
        n=n,
        title=hit.title,
        source_path=hit.source_path,
        url=hit.url,
        heading_path=hit.heading_path,
        page=hit.page,
        quote=quote,
        chunk_id=hit.chunk_id,
    )


def _abstain(
    reason: AbstainReason,
    timings: dict[str, float],
    hits: list[Hit],
    dropped: list[DroppedSentence] | None = None,
    produced: int = 0,
) -> AnswerResult:
    return AnswerResult(None, [], reason, dropped or [], timings, produced, 0, hits)


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)
