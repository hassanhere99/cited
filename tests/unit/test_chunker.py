from cited.ingest.chunker import ChunkConfig, chunk_pages, count_words, split_section

CONFIG = ChunkConfig(max_words=60, target_words=40, min_words=5)


def words(n: int, prefix: str = "w") -> str:
    return " ".join(f"{prefix}{i}" for i in range(n))


def sentences(n: int, per_sentence: int = 10) -> str:
    return " ".join(words(per_sentence, f"s{i}x") + "." for i in range(n))


def chunk(text: str, config: ChunkConfig = CONFIG):
    return chunk_pages([(None, text)], config)


def test_heading_paths_follow_nesting() -> None:
    text = (
        f"# Eng\n\n{words(10, 'a')}\n\n## On-call\n\n{words(10, 'b')}\n\n"
        f"### Pager\n\n{words(10, 'c')}\n\n## Review\n\n{words(10, 'd')}"
    )

    paths = [c.heading_path for c in chunk(text)]

    assert paths == [
        ("Eng",),
        ("Eng", "On-call"),
        ("Eng", "On-call", "Pager"),
        ("Eng", "Review"),
    ]


def test_text_before_first_heading_has_empty_path() -> None:
    chunks = chunk(f"{words(10, 'a')}\n\n# Title\n\n{words(10, 'b')}")

    assert chunks[0].heading_path == ()
    assert chunks[1].heading_path == ("Title",)


def test_heading_text_is_not_part_of_chunk_body() -> None:
    (only,) = chunk(f"# Title\n\n{words(10)}")

    assert only.text == words(10)


def test_h5_is_not_a_split_point() -> None:
    (only,) = chunk(f"# Title\n\n{words(8, 'a')}\n\n##### Deep\n\n{words(8, 'b')}")

    assert "##### Deep" in only.text


def test_hash_lines_inside_code_fence_are_not_headings() -> None:
    text = f"# Title\n\n{words(10)}\n\n```bash\n# not a heading\necho hi\n```\n\n{words(10, 'z')}"

    chunks = chunk(text)

    assert len(chunks) == 1
    assert "# not a heading" in chunks[0].text


def test_section_within_max_words_stays_whole() -> None:
    body = "\n\n".join(words(25, f"p{i}") for i in range(2))

    assert split_section(body, CONFIG) == [body]


def test_long_section_splits_on_paragraphs_near_target() -> None:
    paragraphs = [sentences(3) for _ in range(4)]

    pieces = split_section("\n\n".join(paragraphs), CONFIG)

    assert len(pieces) > 1
    assert pieces[0].startswith(paragraphs[0])
    assert all(count_words(p) <= CONFIG.max_words + 10 for p in pieces)


def test_pieces_overlap_by_the_previous_last_sentence() -> None:
    pieces = split_section("\n\n".join(sentences(1, 30) for _ in range(4)), CONFIG)

    last_sentence_of_first = pieces[0].split("\n\n")[-1]
    assert pieces[1].startswith(last_sentence_of_first)


def test_paragraph_over_max_splits_into_sentences() -> None:
    pieces = split_section(sentences(12), CONFIG)

    assert len(pieces) > 1
    assert all(count_words(p) <= CONFIG.max_words + 10 for p in pieces)
    assert pieces[1].startswith(pieces[0].split("\n\n")[-1])


def test_code_fence_is_never_split() -> None:
    code = "```python\n" + "\n\n".join(f"x{i} = {i}  # {words(10)}" for i in range(20)) + "\n```"
    text = f"{words(30, 'before')}\n\n{code}\n\n{words(30, 'after')}"

    pieces = split_section(text, CONFIG)

    assert sum(code in p for p in pieces) == 1
    assert all(p.count("```") % 2 == 0 for p in pieces)


def test_tiny_tail_is_merged_into_previous_piece() -> None:
    text = f"{words(50, 'a')}\n\n{words(50, 'b')}\n\n{words(3, 'tail')}"

    pieces = split_section(text, CONFIG)

    assert len(pieces) == 2
    assert pieces[-1].endswith(words(3, "tail"))


def test_tiny_section_merges_into_previous_chunk() -> None:
    text = f"# A\n\n{words(20, 'a')}\n\n# B\n\ntiny bit"

    (merged,) = chunk(text)

    assert merged.heading_path == ("A",)
    assert merged.text.endswith("tiny bit")


def test_tiny_first_section_merges_into_next_chunk() -> None:
    text = f"# A\n\ntiny bit\n\n# B\n\n{words(20, 'b')}"

    (merged,) = chunk(text)

    assert merged.text.startswith("tiny bit")
    assert merged.heading_path == ("A",)


def test_document_with_only_tiny_content_keeps_one_chunk() -> None:
    (only,) = chunk("# A\n\nhi")

    assert only.text == "hi"


def test_empty_text_yields_no_chunks() -> None:
    assert chunk("") == []
    assert chunk("# Only a heading") == []


def test_pdf_pages_keep_their_page_number() -> None:
    pages = [(1, words(20, "one")), (2, words(20, "two"))]

    chunks = chunk_pages(pages, CONFIG)

    assert [(c.page, c.text.split()[0]) for c in chunks] == [(1, "one0"), (2, "two0")]


def test_long_pdf_page_splits_within_the_page() -> None:
    chunks = chunk_pages([(3, sentences(12))], CONFIG)

    assert len(chunks) > 1
    assert {c.page for c in chunks} == {3}
