import re
from collections.abc import Sequence
from dataclasses import dataclass, replace

HEADING_RE = re.compile(r"^(#{1,4})[ \t]+(.+?)\s*$")
FENCE_RE = re.compile(r"^\s*(```|~~~)")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass(frozen=True)
class ChunkConfig:
    max_words: int = 350
    target_words: int = 250
    min_words: int = 20


@dataclass(frozen=True)
class Chunk:
    text: str
    heading_path: tuple[str, ...] = ()
    page: int | None = None


@dataclass(frozen=True)
class Section:
    heading_path: tuple[str, ...]
    body: str


@dataclass(frozen=True)
class _Block:
    text: str
    is_code: bool


def count_words(text: str) -> int:
    return len(text.split())


def chunk_pages(pages: Sequence[tuple[int | None, str]], config: ChunkConfig) -> list[Chunk]:
    """Chunk (page number, markdown) pairs; a plain document is a single page numbered None."""
    chunks: list[Chunk] = []
    for page, text in pages:
        for section in split_sections(text):
            chunks.extend(
                Chunk(piece, section.heading_path, page)
                for piece in split_section(section.body, config)
            )
    return merge_tiny(chunks, config.min_words)


def split_sections(text: str) -> list[Section]:
    """Split on H1-H4 headings, ignoring `#` lines inside fenced code."""
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    body: list[str] = []
    in_fence = False

    def flush() -> None:
        content = "\n".join(body).strip()
        if content:
            sections.append(Section(tuple(title for _, title in stack), content))
        body.clear()

    for line in text.splitlines():
        if FENCE_RE.match(line):
            in_fence = not in_fence
        heading = None if in_fence else HEADING_RE.match(line)
        if heading is None:
            body.append(line)
            continue
        flush()
        level = len(heading.group(1))
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, heading.group(2)))
    flush()
    return sections


def split_section(body: str, config: ChunkConfig) -> list[str]:
    """Return the section whole if it fits, else pieces of about `target_words`.

    Pieces break on paragraph boundaries, then sentences. Fenced code is never split. Each piece
    after the first starts with the last sentence of the previous one.
    """
    if count_words(body) <= config.max_words:
        return [body]
    units = [u for block in _blocks(body) for u in _units(block, config.max_words)]
    pieces: list[list[_Block]] = [[]]
    for unit in units:
        current = pieces[-1]
        words = sum(count_words(u.text) for u in current)
        if current and words + count_words(unit.text) > config.max_words:
            pieces.append(current := [])
        current.append(unit)
        if words + count_words(unit.text) >= config.target_words:
            pieces.append([])
    pieces = [p for p in pieces if p]
    if len(pieces) > 1 and _words(pieces[-1]) < config.min_words:
        pieces[-2].extend(pieces.pop())
    return _with_overlap(pieces)


def _words(blocks: list[_Block]) -> int:
    return sum(count_words(b.text) for b in blocks)


def _with_overlap(pieces: list[list[_Block]]) -> list[str]:
    texts: list[str] = []
    for i, piece in enumerate(pieces):
        parts = [b.text for b in piece]
        if i > 0 and not pieces[i - 1][-1].is_code:
            parts.insert(0, _last_sentence(pieces[i - 1][-1].text))
        texts.append("\n\n".join(parts))
    return texts


def _last_sentence(text: str) -> str:
    return [s for s in SENTENCE_SPLIT_RE.split(text) if s.strip()][-1].strip()


def _blocks(body: str) -> list[_Block]:
    """Paragraphs and whole fenced code blocks, in order."""
    blocks: list[_Block] = []
    lines: list[str] = []
    in_fence = False

    def flush(is_code: bool) -> None:
        text = "\n".join(lines).strip()
        if text:
            blocks.append(_Block(text, is_code))
        lines.clear()

    for line in body.splitlines():
        if FENCE_RE.match(line):
            if in_fence:
                lines.append(line)
                flush(is_code=True)
            else:
                flush(is_code=False)
                lines.append(line)
            in_fence = not in_fence
        elif in_fence or line.strip():
            lines.append(line)
        else:
            flush(is_code=False)
    flush(is_code=in_fence)
    return blocks


def _units(block: _Block, max_words: int) -> list[_Block]:
    """Break paragraphs longer than `max_words` into sentences; code stays whole."""
    if block.is_code or count_words(block.text) <= max_words:
        return [block]
    sentences = (s.strip() for s in SENTENCE_SPLIT_RE.split(block.text))
    return [_Block(s, False) for s in sentences if s]


def merge_tiny(chunks: list[Chunk], min_words: int) -> list[Chunk]:
    """Fold chunks under `min_words` into the previous chunk, or the next if there is none."""
    merged: list[Chunk] = []
    carry: Chunk | None = None
    for chunk in chunks:
        if carry is not None:
            chunk = replace(
                chunk,
                text=f"{carry.text}\n\n{chunk.text}",
                heading_path=carry.heading_path,
                page=carry.page,
            )
            carry = None
        if count_words(chunk.text) >= min_words:
            merged.append(chunk)
        elif merged:
            previous = merged[-1]
            merged[-1] = replace(previous, text=f"{previous.text}\n\n{chunk.text}")
        else:
            carry = chunk
    if carry is not None:
        merged.append(carry)
    return merged
