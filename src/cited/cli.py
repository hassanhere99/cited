from importlib.metadata import version as package_version
from pathlib import Path
from typing import Annotated

import typer
from qdrant_client import QdrantClient

from cited.config import Settings
from cited.ingest.pipeline import ingest
from cited.logging import configure_logging
from cited.retrieval.embed import FastEmbedDense, FastEmbedSparse
from cited.retrieval.store import ChunkStore

app = typer.Typer(no_args_is_help=True, add_completion=False)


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
