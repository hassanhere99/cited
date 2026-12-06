import math
import time
from dataclasses import dataclass

from cited.eval.metrics import mean
from cited.eval.questions import Question
from cited.generation.answer import Answerer, AnswerResult


@dataclass(frozen=True)
class AnswerOutcome:
    question: Question
    result: AnswerResult
    latency_ms: float

    @property
    def source_hit(self) -> bool:
        cited = {c.source_path for c in self.result.citations}
        return not cited.isdisjoint(self.question.expected_sources)


def run_answers(answerer: Answerer, questions: list[Question]) -> list[AnswerOutcome]:
    outcomes = []
    for q in questions:
        start = time.perf_counter()
        result = answerer.answer(q.question, ["all"])
        outcomes.append(AnswerOutcome(q, result, (time.perf_counter() - start) * 1000))
    return outcomes


def percentile(values: list[float], fraction: float) -> float:
    """Nearest-rank percentile."""
    ranked = sorted(values)
    return ranked[max(math.ceil(fraction * len(ranked)) - 1, 0)]


def summarize(outcomes: list[AnswerOutcome]) -> dict[str, float]:
    """Rates are over the group they name; source hit is over answered answerable questions."""
    answerable = [o for o in outcomes if o.question.answerable]
    unanswerable = [o for o in outcomes if not o.question.answerable]
    answered = [o for o in outcomes if not o.result.abstained]
    answered_answerable = [o for o in answerable if not o.result.abstained]
    produced = sum(o.result.citations_produced for o in outcomes)
    latencies = [o.latency_ms for o in outcomes]
    return {
        "answered_rate_answerable": mean([not o.result.abstained for o in answerable]),
        "correct_abstention_rate_unanswerable": mean([o.result.abstained for o in unanswerable]),
        "citation_validity_rate": (
            sum(o.result.citations_valid for o in outcomes) / produced if produced else 0.0
        ),
        "answers_with_dropped_sentence": mean([bool(o.result.dropped_sentences) for o in answered])
        if answered
        else 0.0,
        "source_hit_rate": mean([o.source_hit for o in answered_answerable])
        if answered_answerable
        else 0.0,
        "p50_latency_ms": percentile(latencies, 0.5),
        "p95_latency_ms": percentile(latencies, 0.95),
    }


def details(outcomes: list[AnswerOutcome]) -> list[dict]:
    return [
        {
            "id": o.question.id,
            "question": o.question.question,
            "answerable": o.question.answerable,
            "answer": o.result.answer,
            "abstain_reason": o.result.abstain_reason,
            "cited_sources": [c.source_path for c in o.result.citations],
            "expected_sources": o.question.expected_sources,
            "dropped_sentences": [
                {"text": d.text, "reasons": d.reasons} for d in o.result.dropped_sentences
            ],
            "citations_produced": o.result.citations_produced,
            "citations_valid": o.result.citations_valid,
            "latency_ms": round(o.latency_ms, 1),
        }
        for o in outcomes
    ]


def markdown_table(metrics: dict[str, float]) -> str:
    rows = [
        f"| {name} | {value:.0f} |" if name.endswith("_ms") else f"| {name} | {value:.3f} |"
        for name, value in metrics.items()
    ]
    return "\n".join(["| metric | value |", "|---|---|", *rows])
