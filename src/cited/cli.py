import json
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Annotated

import typer

from cited.config import Settings
from cited.eval import answer as answer_eval
from cited.eval.questions import load_questions
from cited.eval.run import (
    GATED_MODE,
    calibration_summary,
    check_baseline,
    evaluate,
    markdown_table,
    write_report,
)
from cited.generation.answer import Answerer
from cited.generation.llm import AnthropicLLM
from cited.ingest.pipeline import ingest
from cited.logging import configure_logging
from cited.retrieval.embed import FastEmbedDense, FastEmbedSparse
from cited.retrieval.rerank import FastEmbedReranker
from cited.retrieval.search import Searcher, SearchMode
from cited.retrieval.store import ChunkStore, connect

app = typer.Typer(no_args_is_help=True, add_completion=False)
eval_app = typer.Typer(no_args_is_help=True, help="Run evaluations.")
app.add_typer(eval_app, name="eval")


@app.command()
def version() -> None:
    """Print the installed version."""
    typer.echo(package_version("cited"))


@app.command("ingest")
def ingest_command(
    path: Annotated[Path, typer.Argument(exists=True, file_okay=False, help="Corpus root.")],
    prune: Annotated[bool, typer.Option(help="Delete documents whose files are gone.")] = False,
) -> None:
    """Load, chunk, embed and index every document under PATH."""
    settings = Settings()
    configure_logging(settings.log_level)
    store = ChunkStore(connect(settings), settings.collection)
    dense = FastEmbedDense(settings.dense_model, settings.model_cache_dir, settings.onnx_threads)
    sparse = FastEmbedSparse(settings.sparse_model, settings.model_cache_dir, settings.onnx_threads)
    report = ingest(path, store, dense, sparse, prune, settings)
    typer.echo(
        f"added={report.added} updated={report.updated} skipped={report.skipped} "
        f"deleted={report.deleted} chunks={report.chunks}"
    )


def _searcher(settings: Settings) -> Searcher:
    return Searcher(
        ChunkStore(connect(settings), settings.collection),
        FastEmbedDense(settings.dense_model, settings.model_cache_dir, settings.onnx_threads),
        FastEmbedSparse(settings.sparse_model, settings.model_cache_dir, settings.onnx_threads),
        FastEmbedReranker(settings.reranker_model, settings.model_cache_dir, settings.onnx_threads),
        settings,
    )


@eval_app.command("retrieval")
def eval_retrieval(
    questions: Annotated[Path, typer.Option(exists=True, dir_okay=False)] = Path(
        "eval/questions.jsonl"
    ),
    corpus: Annotated[Path, typer.Option(exists=True, file_okay=False)] = Path(
        "corpus/posthog-handbook"
    ),
    modes: Annotated[list[SearchMode] | None, typer.Option("--modes")] = None,
    out: Annotated[Path, typer.Option()] = Path("eval/results/retrieval.json"),
    baseline: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
    tolerance: Annotated[float, typer.Option()] = 0.03,
) -> None:
    """Score every search mode on the golden set against the indexed corpus."""
    modes = modes or list(SearchMode)
    if baseline and GATED_MODE not in modes:
        raise typer.BadParameter(f"--baseline needs --modes to include {GATED_MODE.value}")
    settings = Settings()
    searcher = _searcher(settings)
    report = evaluate(searcher, load_questions(questions, corpus), modes)
    write_report(report, out)
    typer.echo(markdown_table(report))
    if GATED_MODE in modes:
        typer.echo("\n" + calibration_summary(report))
    if baseline:
        failures = check_baseline(report, json.loads(baseline.read_text()), tolerance)
        for failure in failures:
            typer.echo(f"REGRESSION: {failure}", err=True)
        if failures:
            raise typer.Exit(1)


@eval_app.command("answer")
def eval_answer(
    questions: Annotated[Path, typer.Option(exists=True, dir_okay=False)] = Path(
        "eval/questions.jsonl"
    ),
    corpus: Annotated[Path, typer.Option(exists=True, file_okay=False)] = Path(
        "corpus/posthog-handbook"
    ),
    out: Annotated[Path, typer.Option()] = Path("eval/results/answer.json"),
) -> None:
    """Answer every golden question with the real LLM (needs ANTHROPIC_API_KEY)."""
    settings = Settings()
    if not settings.anthropic_api_key:
        raise typer.BadParameter("ANTHROPIC_API_KEY is not set")
    answerer = Answerer(_searcher(settings), AnthropicLLM(settings), settings)
    outcomes = answer_eval.run_answers(answerer, load_questions(questions, corpus))
    metrics = answer_eval.summarize(outcomes)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"metrics": metrics, "questions": answer_eval.details(outcomes)}, indent=2)
        + "\n"
    )
    typer.echo(answer_eval.markdown_table(metrics))
