from fastapi.testclient import TestClient

from cited.config import Settings
from cited.main import create_app


def client() -> TestClient:
    return TestClient(
        create_app(Settings(qdrant_url="http://localhost:6333", api_keys='{"k": ["all"]}'))
    )


def test_index_is_public_html_with_strict_csp() -> None:
    response = client().get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert response.headers["content-security-policy"].startswith("default-src 'self'")
    assert "frame-ancestors 'none'" in response.headers["content-security-policy"]
    assert 'src="/static/app.js"' in response.text


def test_page_has_no_inline_script_or_style() -> None:
    html = client().get("/").text

    assert "<style" not in html
    assert " onclick=" not in html
    assert "<script>" not in html


def test_static_assets_are_served_without_a_key() -> None:
    c = client()

    js = c.get("/static/app.js")
    css = c.get("/static/app.css")

    assert js.status_code == 200
    assert "javascript" in js.headers["content-type"]
    assert css.status_code == 200
    assert css.headers["content-type"].startswith("text/css")


def test_untrusted_text_is_never_assigned_as_html() -> None:
    js = client().get("/static/app.js").text

    assert "innerHTML" not in js
    assert "insertAdjacentHTML" not in js
