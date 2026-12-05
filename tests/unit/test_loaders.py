import re
from pathlib import Path

from cited.ingest.loaders import clean_mdx, discover, load_document
from tests.helpers import make_pdf

CORPUS = Path(__file__).parents[2] / "corpus" / "posthog-handbook"


def write(root: Path, name: str, content: str) -> Path:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_clean_mdx_removes_imports_and_component_tags_but_keeps_inner_text() -> None:
    text = (
        'import Tab from "components/Tab"\n'
        "\n"
        "<CalloutBox>\n"
        "Keep this.\n"
        "</CalloutBox>\n"
        "\n"
        '<TeamMember name="Jo" photo /> can upload videos.\n'
        '<PrivateLink url="https://x.test">The tracker</PrivateLink> is internal.\n'
        "<Snippet/>\n"
        "{/* hidden */}\n"
        "Plain <details> html stays."
    )

    assert clean_mdx(text) == (
        "Keep this.\n\n can upload videos.\nThe tracker is internal.\n\nPlain <details> html stays."
    )


def test_clean_mdx_removes_multiline_opening_tags() -> None:
    text = '<Step\n  title="One"\n  badge="x"\n>\nDo it.\n</Step>'

    assert clean_mdx(text) == "Do it."


def test_clean_mdx_leaves_code_fences_and_inline_code_alone() -> None:
    text = (
        "Use `<ProductScreenshot />` like so:\n\n"
        '```tsx\nimport X from "x"\n<ProductScreenshot\n  alt="a"\n/>\n```\n\nDone.'
    )

    assert clean_mdx(text) == text


def test_markdown_title_from_frontmatter(tmp_path: Path) -> None:
    write(tmp_path, "a.md", "---\ntitle: From front\n---\n\n# Heading\n\nBody text.")

    doc = load_document(tmp_path / "a.md", tmp_path)

    assert doc.title == "From front"
    assert doc.pages == [(None, "# Heading\n\nBody text.")]
    assert doc.allowed_groups == ["all"]


def test_title_falls_back_to_first_h1_then_filename(tmp_path: Path) -> None:
    write(tmp_path, "h1.md", "Intro\n\n## Sub\n\n# Real title\n\ntext")
    write(tmp_path, "plain-name.md", "```sh\n# comment, not a title\n```")

    assert load_document(tmp_path / "h1.md", tmp_path).title == "Real title"
    assert load_document(tmp_path / "plain-name.md", tmp_path).title == "plain-name"


def test_allowed_groups_from_frontmatter(tmp_path: Path) -> None:
    write(tmp_path, "a.md", "---\nallowed_groups: [eng, ops]\n---\ntext")
    write(tmp_path, "b.md", "---\nallowed_groups: eng\n---\ntext")

    assert load_document(tmp_path / "a.md", tmp_path).allowed_groups == ["eng", "ops"]
    assert load_document(tmp_path / "b.md", tmp_path).allowed_groups == ["eng"]


def test_url_is_only_derived_from_url_base(tmp_path: Path) -> None:
    path = write(tmp_path, "eng/on-call.mdx", "text")
    write(tmp_path, "eng/index.md", "text")
    write(tmp_path, "_snippets/x.md", "text")

    assert load_document(path, tmp_path).url is None
    with_base = load_document(path, tmp_path, "https://docs.test/handbook/")
    assert with_base.url == "https://docs.test/handbook/eng/on-call"
    index = load_document(tmp_path / "eng/index.md", tmp_path, "https://docs.test")
    assert index.url == "https://docs.test/eng"
    snippet = load_document(tmp_path / "_snippets/x.md", tmp_path, "https://docs.test")
    assert snippet.url is None


def test_frontmatter_url_wins(tmp_path: Path) -> None:
    path = write(tmp_path, "a.md", "---\nurl: https://elsewhere.test/a\n---\ntext")

    assert load_document(path, tmp_path, "https://docs.test").url == "https://elsewhere.test/a"


def test_ids_and_hashes_are_stable_and_content_sensitive(tmp_path: Path) -> None:
    path = write(tmp_path, "a/b.md", "one")
    first = load_document(path, tmp_path)
    path.write_text("two")
    second = load_document(path, tmp_path)

    assert first.doc_id == second.doc_id
    assert first.content_hash != second.content_hash
    assert first.source_path == "a/b.md"


def test_html_is_converted_to_markdown(tmp_path: Path) -> None:
    html = (
        "<html><head><style>p{}</style></head>"
        "<body><h1>Hi</h1><p>A <b>bold</b> move.</p></body></html>"
    )
    write(tmp_path, "page.html", html)

    doc = load_document(tmp_path / "page.html", tmp_path)

    assert doc.title == "Hi"
    assert doc.pages == [(None, "# Hi\n\nA **bold** move.")]


def test_pdf_pages_are_one_page_each(tmp_path: Path) -> None:
    (tmp_path / "r.pdf").write_bytes(make_pdf(["First page text", "Second page text"]))

    doc = load_document(tmp_path / "r.pdf", tmp_path)

    assert doc.title == "r"
    assert doc.pages == [(1, "First page text"), (2, "Second page text")]


def test_discover_skips_unsupported_files_and_source_metadata(tmp_path: Path) -> None:
    for name in ("a.md", "b/c.mdx", "d.html", "SOURCE.md", "LICENSE", "img.png"):
        write(tmp_path, name, "x")

    assert [p.name for p in discover(tmp_path)] == ["a.md", "c.mdx", "d.html"]


def test_every_vendored_corpus_file_loads_clean() -> None:
    paths = discover(CORPUS)
    assert len(paths) > 300

    docs = [load_document(p, CORPUS) for p in paths]

    assert all(d.title and d.pages[0][1] for d in docs)
    assert len({d.doc_id for d in docs}) == len(docs)


def test_real_mdx_file_has_no_component_tags_outside_code() -> None:
    doc = load_document(CORPUS / "content/posthog-style-guide.md", CORPUS)
    prose = re.sub(r"```.*?```|`[^`\n]*`", "", doc.pages[0][1], flags=re.DOTALL)

    assert not re.search(r"</?[A-Z]\w", prose)
    assert "Markdown\nPreview" in prose


def test_real_mdx_file_keeps_its_code_samples() -> None:
    doc = load_document(CORPUS / "engineering/posthog-com/markdown.mdx", CORPUS)

    assert doc.title == "MDX components"
    assert "<ProductScreenshot" in doc.pages[0][1]
