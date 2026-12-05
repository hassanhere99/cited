from importlib.metadata import version as package_version

import typer

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.callback()
def main() -> None:
    """Cited command line."""


@app.command()
def version() -> None:
    """Print the installed version."""
    typer.echo(package_version("cited"))
