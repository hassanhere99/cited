import json
import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

from cited.eval.metrics import hit_at_k, mean, reciprocal_rank, unique_sources
from cited.eval.questions import Question
from cited.retrieval.search import Searcher, SearchMode

KS = (1, 3, 6)
GATED_MODE = SearchMode.HYBRID_RERANK
ANSWERABLE_RECALL = 0.95


@dataclass(frozen=True)
class Outcome:
    question: Question
    sources: list[str]
    latency_ms: float
    top_score: float | None = None


def run_mode(searcher: Searcher, questions: list[Question], mode: SearchMode) -> list[Outcome]:
    outcomes = []
    for q in questions:
        start = time.perf_counter()
        hits = searcher.search(q.question, ["all"], mode=mode, top_k=max(KS))
        latency_ms = (time.perf_counter() - start) * 1000
        outcomes.append(
            Outcome(q, [h.source_path for h in hits], latency_ms, hits[0].score if hits else None)
        )
    return outcomes


def summarize(outcomes: list[Outcome]) -> dict[str, float]:
    """Retrieval metrics over answerable questions; latency over every question asked."""
    answerable = [o for o in outcomes if o.question.answerable]
    summary = {
        f"hit@{k}": mean([hit_at_k(o.sources, o.question.expected_sources, k) for o in answerable])
        for k in KS
    }
    summary["mrr"] = mean(
        [reciprocal_rank(o.sources, o.question.expected_sources) for o in answerable]
    )
    summary["p50_latency_ms"] = statistics.median(o.latency_ms for o in outcomes)
    return summary


def score_calibration(outcomes: list[Outcome]) -> dict:
    """Top-hit scores by answerability, and the abstention threshold they imply.

    The threshold is the highest score that keeps at least ANSWERABLE_RECALL of the
    answerable questions at or above it.
    """
    scored = [(o.question.answerable, o.top_score) for o in outcomes if o.top_score is not None]
    answerable = sorted(score for flag, score in scored if flag)
    unanswerable = sorted(score for flag, score in scored if not flag)
    threshold = answerable[math.floor((1 - ANSWERABLE_RECALL) * len(answerable))]
    return {
        "answerable": answerable,
        "unanswerable": unanswerable,
        "threshold": threshold,
        "unanswerable_below_threshold": sum(score < threshold for score in unanswerable),
    }


def misses(outcomes: list[Outcome]) -> list[dict]:
    """Answerable questions whose expected sources are absent from the top 6."""
    return [
        {
            "id": o.question.id,
            "question": o.question.question,
            "expected": o.question.expected_sources,
            "got_top3": unique_sources(o.sources)[:3],
        }
        for o in outcomes
        if o.question.answerable and not hit_at_k(o.sources, o.question.expected_sources, max(KS))
    ]


def evaluate(searcher: Searcher, questions: list[Question], modes: list[SearchMode]) -> dict:
    results: dict[str, dict] = {}
    for mode in modes:
        outcomes = run_mode(searcher, questions, mode)
        results[mode.value] = {
            "metrics": summarize(outcomes),
            "misses": misses(outcomes),
            "top_scores": [
                {"id": o.question.id, "answerable": o.question.answerable, "score": o.top_score}
                for o in outcomes
            ],
            "calibration": score_calibration(outcomes),
        }
    answerable = sum(q.answerable for q in questions)
    return {
        "questions": {"total": len(questions), "answerable": answerable},
        "modes": results,
    }


def markdown_table(report: dict) -> str:
    header = "| mode | hit@1 | hit@3 | hit@6 | MRR | p50 latency (ms) |\n|---|---|---|---|---|---|"
    rows = []
    for mode, result in report["modes"].items():
        m = result["metrics"]
        rows.append(
            f"| {mode} | {m['hit@1']:.3f} | {m['hit@3']:.3f} | {m['hit@6']:.3f} "
            f"| {m['mrr']:.3f} | {m['p50_latency_ms']:.0f} |"
        )
    return "\n".join([header, *rows])


def calibration_summary(report: dict) -> str:
    """Score distributions of the gated mode, to choose `min_rerank_score` from."""
    calibration = report["modes"][GATED_MODE.value]["calibration"]
    answerable, unanswerable = calibration["answerable"], calibration["unanswerable"]
    lines = [
        f"{GATED_MODE.value} top score, answerable (n={len(answerable)}): "
        f"min {answerable[0]:.3f}, median {statistics.median(answerable):.3f}, "
        f"max {answerable[-1]:.3f}",
        f"lowest 5 answerable: {[round(s, 3) for s in answerable[:5]]}",
        f"unanswerable (n={len(unanswerable)}): {[round(s, 3) for s in unanswerable]}",
        f"threshold keeping {ANSWERABLE_RECALL:.0%} of answerable: "
        f"{calibration['threshold']:.3f}, catches "
        f"{calibration['unanswerable_below_threshold']} of {len(unanswerable)} unanswerable",
    ]
    return "\n".join(lines)


def check_baseline(report: dict, baseline: dict, tolerance: float) -> list[str]:
    """Regressions of the gated mode's hit@6 and MRR beyond tolerance."""
    current = report["modes"][GATED_MODE.value]["metrics"]
    expected = baseline["modes"][GATED_MODE.value]["metrics"]
    return [
        f"{GATED_MODE.value} {name} {current[name]:.3f} is below "
        f"baseline {expected[name]:.3f} - {tolerance}"
        for name in ("hit@6", "mrr")
        if current[name] < expected[name] - tolerance
    ]


def write_report(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
