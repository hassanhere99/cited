import pytest

from cited.eval.answer import percentile, run_answers, summarize
from cited.eval.questions import Question
from cited.eval.run import Outcome, calibration_summary, score_calibration
from tests.fakes import FakeLLM
from tests.unit.test_answer import DUE, QUESTION, make_answerer, sentence, tool_output


def question(id: str, text: str, sources: list[str]) -> Question:
    return Question(id=id, question=text, expected_sources=sources, answerable=bool(sources))


def test_answer_summary_counts_each_rate_over_its_own_group() -> None:
    llm = FakeLLM(
        tool_output(
            sentence("Day five.", DUE),
            sentence("Bogus.", ("S1", "nothing like this")),
        )
    )
    questions = [
        question("q1", QUESTION, ["finance/expenses.md"]),
        question("q2", QUESTION, ["people/offsite.md"]),
        question("q3", "zzz qqq", []),
    ]

    outcomes = run_answers(make_answerer(llm), questions)
    metrics = summarize(outcomes)

    assert metrics["answered_rate_answerable"] == 1.0
    assert metrics["correct_abstention_rate_unanswerable"] == 1.0
    assert metrics["citation_validity_rate"] == 0.5
    assert metrics["answers_with_dropped_sentence"] == 1.0
    assert metrics["source_hit_rate"] == 0.5
    assert metrics["p50_latency_ms"] <= metrics["p95_latency_ms"]
    assert len(llm.calls) == 2


def test_percentile_is_nearest_rank() -> None:
    values = [float(v) for v in range(1, 101)]

    assert percentile(values, 0.5) == 50
    assert percentile(values, 0.95) == 95
    assert percentile([7.0], 0.95) == 7.0


def outcome(answerable: bool, score: float | None) -> Outcome:
    q = question("q", "?", ["a.md"] if answerable else [])
    return Outcome(q, [], 1.0, score)


def test_score_calibration_keeps_95_percent_of_answerable_above_threshold() -> None:
    outcomes = [outcome(True, s / 100) for s in range(1, 41)]
    outcomes += [outcome(False, 0.015), outcome(False, 0.02), outcome(False, 0.9)]

    calibration = score_calibration(outcomes)

    assert calibration["threshold"] == pytest.approx(0.03)
    assert sum(s >= calibration["threshold"] for s in calibration["answerable"]) >= 38
    assert calibration["unanswerable_below_threshold"] == 2


def test_calibration_summary_reports_the_numbers() -> None:
    outcomes = [outcome(True, s / 100) for s in range(1, 41)] + [outcome(False, 0.015)]
    report = {"modes": {"hybrid_rerank": {"calibration": score_calibration(outcomes)}}}

    summary = calibration_summary(report)

    assert "answerable (n=40)" in summary
    assert "catches 1 of 1 unanswerable" in summary
