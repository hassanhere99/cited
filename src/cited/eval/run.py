import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

from cited.eval.metrics import hit_at_k, mean, reciprocal_rank, unique_sources
from cited.eval.questions import Question
from cited.retrieval.search import Searcher, SearchMode

KS = (1, 3, 6)
GATED_MODE = SearchMode.HYBRID_RERANK


@dataclass(frozen=True)
class Outcome:
    question: Question
    sources: list[str]
    latency_ms: float


def run_mode(searcher: Searcher, questions: list[Question], mode: SearchMode) -> list[Outcome]:
    outcomes = []
    for q in questions:
        start = time.perf_counter()
        hits = searcher.search(q.question, ["all"], mode=mode, top_k=max(KS))
        latency_ms = (time.perf_counter() - start) * 1000
        outcomes.append(Outcome(q, [h.source_path for h in hits], latency_ms))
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
        results[mode.value] = {"metrics": summarize(outcomes), "misses": misses(outcomes)}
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
