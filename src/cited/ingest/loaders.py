import hashlib
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import frontmatter
from bs4 import BeautifulSoup
from markdownify import markdownify
from pypdf import PdfReader

from cited.ingest.chunker import FENCE_RE, HEADING_RE

MARKDOWN_SUFFIXES = {".md", ".mdx"}
HTML_SUFFIXES = {".html", ".htm"}
SUPPORTED_SUFFIXES = MARKDOWN_SUFFIXES | HTML_SUFFIXES | {".pdf"}
IGNORED_NAMES = {"SOURCE.md"}
DEFAULT_GROUPS = ["all"]

MDX_IMPORT_RE = re.compile(
    r"^[ \t]*(import\s+(.+\s+from\s+)?['\"].*|export\s+(const|default|function|\{).*)$\n?",
    re.MULTILINE,
)
BLANK_LINE_RE = re.compile(r"^[ \t]+$", re.MULTILINE)
JSX_COMMENT_RE = re.compile(r"\{/\*.*?\*/\}", re.DOTALL)
# Inline code is matched first so that `<Tab />` written in prose survives.
JSX_TAG_RE = re.compile(r"(`[^`\n]*`)|</?[A-Z][\w.]*(?:[\s/][^<>]*)?>")
BLANK_RUN_RE = re.compile(r"\n{3,}")


@dataclass(frozen=True)
class Document:
    doc_id: str
    source_path: str
    title: str
    url: str | None
    content_hash: str
    allowed_groups: list[str]
    pages: list[tuple[int | None, str]]
    """(page number, markdown). Markdown and HTML are one page numbered None; PDFs are 1-based."""


def discover(root: Path) -> list[Path]:
    return sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES and p.name not in IGNORED_NAMES
    )


def load_document(path: Path, root: Path, url_base: str = "") -> Document:
    raw = path.read_bytes()
    source_path = path.relative_to(root).as_posix()
    suffix = path.suffix.lower()
    metadata: dict = {}
    if suffix in MARKDOWN_SUFFIXES:
        post = frontmatter.loads(raw.decode("utf-8"))
        metadata = post.metadata
        pages = [(None, clean_mdx(post.content))]
    elif suffix in HTML_SUFFIXES:
        pages = [(None, _html_to_markdown(raw.decode("utf-8")))]
    else:
        pages = _pdf_pages(path)
    return Document(
        doc_id=hashlib.sha1(source_path.encode()).hexdigest(),
        source_path=source_path,
        title=_title(metadata, pages, path),
        url=_url(metadata, source_path, url_base),
        content_hash=hashlib.sha256(raw).hexdigest(),
        allowed_groups=_groups(metadata),
        pages=pages,
    )


def clean_mdx(text: str) -> str:
    """Drop MDX imports, JSX comments and component tags, keeping text between tags."""
    return BLANK_RUN_RE.sub("\n\n", "".join(_outside_fences(text))).strip()


def _outside_fences(text: str) -> Iterator[str]:
    prose: list[str] = []
    in_fence = False
    for line in text.splitlines(keepends=True):
        if FENCE_RE.match(line):
            if not in_fence:
                yield _strip_jsx("".join(prose))
                prose.clear()
            yield line
            in_fence = not in_fence
        elif in_fence:
            yield line
        else:
            prose.append(line)
    yield _strip_jsx("".join(prose))


def _strip_jsx(prose: str) -> str:
    prose = MDX_IMPORT_RE.sub("", prose)
    prose = JSX_COMMENT_RE.sub("", prose)
    prose = JSX_TAG_RE.sub(lambda m: m.group(1) or "", prose)
    return BLANK_LINE_RE.sub("", prose)


def _html_to_markdown(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for element in soup(["script", "style"]):
        element.decompose()
    return BLANK_RUN_RE.sub("\n\n", markdownify(str(soup), heading_style="ATX")).strip()


def _pdf_pages(path: Path) -> list[tuple[int | None, str]]:
    reader = PdfReader(path)
    pages = [(n, (page.extract_text() or "").strip()) for n, page in enumerate(reader.pages, 1)]
    return [(n, text) for n, text in pages if text]


def _title(metadata: dict, pages: list[tuple[int | None, str]], path: Path) -> str:
    if metadata.get("title"):
        return str(metadata["title"]).strip()
    for _, text in pages:
        for line in _lines_outside_fences(text):
            heading = HEADING_RE.match(line)
            if heading and len(heading.group(1)) == 1:
                return heading.group(2)
    return path.stem


def _lines_outside_fences(text: str) -> Iterator[str]:
    in_fence = False
    for line in text.splitlines():
        if FENCE_RE.match(line):
            in_fence = not in_fence
        elif not in_fence:
            yield line


def _url(metadata: dict, source_path: str, url_base: str) -> str | None:
    if metadata.get("url"):
        return str(metadata["url"])
    parts = Path(source_path).with_suffix("").parts
    if parts[-1] == "index":
        parts = parts[:-1]
    if not url_base or any(part.startswith("_") for part in parts):
        return None
    return "/".join([url_base.rstrip("/"), *parts])


def _groups(metadata: dict) -> list[str]:
    groups = metadata.get("allowed_groups")
    if not groups:
        return list(DEFAULT_GROUPS)
    return [groups] if isinstance(groups, str) else [str(g) for g in groups]
