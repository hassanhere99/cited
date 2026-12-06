from fastapi.testclient import TestClient
from typer.testing import CliRunner

from cited.cli import app as cli_app
from cited.config import Settings
from cited.main import create_app


def test_healthz_returns_ok() -> None:
    client = TestClient(
        create_app(Settings(qdrant_url="http://localhost:6333", allow_anonymous=True))
    )

    response = client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_settings_read_environment(monkeypatch) -> None:
    monkeypatch.setenv("COLLECTION", "other")

    assert Settings().collection == "other"


def test_cli_version_prints_package_version() -> None:
    result = CliRunner().invoke(cli_app, ["version"])

    assert result.exit_code == 0
    assert result.stdout.strip() == "0.1.0"
