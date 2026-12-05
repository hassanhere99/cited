import json
from pathlib import Path

import pytest

from cited.eval.metrics import hit_at_k, mean, reciprocal_rank
from cited.eval.questions import load_questions
from cited.eval.run import Outcome, Question, check_baseline, misses, summarize

REPO = Path(__file__).parents[2]


def test_hit_at_k_counts_distinct_sources_not_chunks() -> None:
    ranked = ["a.md", "a.md", "a.md", "b.md"]

    assert not hit_at_k(ranked, ["b.md"], 1)
    assert hit_at_k(ranked, ["b.md"], 2)


def test_hit_at_k_accepts_any_expected_source() -> None:
    assert hit_at_k(["x.md", "b.md"], ["a.md", "b.md"], 2)
    assert not hit_at_k(["x.md", "y.md"], ["a.md"], 2)


def test_reciprocal_rank_uses_first_expected_source_by_distinct_rank() -> None:
    ranked = ["x.md", "x.md", "a.md", "b.md"]

    assert reciprocal_rank(ranked, ["b.md", "a.md"]) == pytest.approx(1 / 2)
    assert reciprocal_rank(ranked, ["z.md"]) == 0.0


def question(id: str, sources: list[str]) -> Question:
    return Question(id=id, question=f"q {id}", expected_sources=sources, answerable=bool(sources))


def test_summary_averages_answerable_questions_only() -> None:
    outcomes = [
        Outcome(question("q1", ["a.md"]), ["a.md", "b.md"], 10.0),
        Outcome(question("q2", ["c.md"]), ["x.md", "y.md", "c.md"], 30.0),
        Outcome(question("q3", []), ["a.md"], 20.0),
    ]

    summary = summarize(outcomes)

    assert summary["hit@1"] == 0.5
    assert summary["hit@3"] == 1.0
    assert summary["mrr"] == pytest.approx((1 + 1 / 3) / 2)
    assert summary["p50_latency_ms"] == 20.0


def test_misses_lists_expected_and_top_three() -> None:
    outcomes = [
        Outcome(question("q1", ["a.md"]), ["a.md"], 1.0),
        Outcome(question("q2", ["c.md"]), ["x.md", "x.md", "y.md", "z.md", "w.md"], 1.0),
    ]

    assert misses(outcomes) == [
        {"id": "q2", "question": "q q2", "expected": ["c.md"], "got_top3": ["x.md", "y.md", "z.md"]}
    ]


def report(hit6: float, mrr: float) -> dict:
    return {"modes": {"hybrid_rerank": {"metrics": {"hit@6": hit6, "mrr": mrr}}}}


def test_baseline_allows_drops_within_tolerance_and_flags_larger_ones() -> None:
    baseline = report(0.90, 0.70)

    assert check_baseline(report(0.88, 0.68), baseline, 0.03) == []
    failures = check_baseline(report(0.80, 0.70), baseline, 0.03)
    assert len(failures) == 1 and "hit@6" in failures[0]


def test_mean() -> None:
    assert mean([1, 0, 0.5]) == 0.5


def test_load_rejects_duplicate_ids_and_missing_sources(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("x")
    path = tmp_path / "q.jsonl"
    row = {"id": "q1", "question": "?", "expected_sources": ["a.md"], "answerable": True}

    path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        load_questions(path, tmp_path)

    path.write_text(json.dumps({**row, "expected_sources": ["nope.md"]}) + "\n")
    with pytest.raises(ValueError, match=r"nope\.md"):
        load_questions(path, tmp_path)


def test_unanswerable_question_must_have_no_sources() -> None:
    with pytest.raises(ValueError):
        Question(id="q", question="?", expected_sources=["a.md"], answerable=False)


def test_golden_set_is_valid_against_the_real_corpus() -> None:
    questions = load_questions(
        REPO / "eval" / "questions.jsonl", REPO / "corpus" / "posthog-handbook"
    )

    assert 45 <= len(questions) <= 55
    assert 6 <= sum(not q.answerable for q in questions) <= 10
