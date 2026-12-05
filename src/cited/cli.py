import json
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Annotated

import typer
from qdrant_client import QdrantClient

from cited.config import Settings
from cited.eval.questions import load_questions
from cited.eval.run import GATED_MODE, check_baseline, evaluate, markdown_table, write_report
from cited.ingest.pipeline import ingest
from cited.logging import configure_logging
from cited.retrieval.embed import FastEmbedDense, FastEmbedSparse
from cited.retrieval.rerank import FastEmbedReranker
from cited.retrieval.search import Searcher, SearchMode
from cited.retrieval.store import ChunkStore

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
    store = ChunkStore(QdrantClient(url=settings.qdrant_url), settings.collection)
    dense = FastEmbedDense(settings.dense_model, settings.model_cache_dir)
    sparse = FastEmbedSparse(settings.sparse_model, settings.model_cache_dir)
    report = ingest(path, store, dense, sparse, prune, settings)
    typer.echo(
        f"added={report.added} updated={report.updated} skipped={report.skipped} "
        f"deleted={report.deleted} chunks={report.chunks}"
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
    searcher = Searcher(
        ChunkStore(QdrantClient(url=settings.qdrant_url), settings.collection),
        FastEmbedDense(settings.dense_model, settings.model_cache_dir),
        FastEmbedSparse(settings.sparse_model, settings.model_cache_dir),
        FastEmbedReranker(settings.reranker_model, settings.model_cache_dir),
        settings,
    )
    report = evaluate(searcher, load_questions(questions, corpus), modes)
    write_report(report, out)
    typer.echo(markdown_table(report))
    if baseline:
        failures = check_baseline(report, json.loads(baseline.read_text()), tolerance)
        for failure in failures:
            typer.echo(f"REGRESSION: {failure}", err=True)
        if failures:
            raise typer.Exit(1)
