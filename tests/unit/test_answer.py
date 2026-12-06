import pytest
from qdrant_client import QdrantClient

from cited.config import Settings
from cited.generation.answer import AbstainReason, Answerer
from cited.generation.llm import LLMOutputError
from cited.retrieval.search import Searcher
from cited.retrieval.store import ChunkStore, StoredChunk
from tests.fakes import FakeDenseEmbedder, FakeLLM, FakeReranker, FakeSparseEmbedder

EXPENSES = (
    "Expense reports are due on the fifth business day of each month. "
    "Late reports are reimbursed in the next cycle."
)
OFFSITE = "Our offsite happens every June in a different city, chosen by a vote of the team."
QUESTION = "when are expense reports due"


def chunk(doc_id: str, path: str, title: str, text: str, groups: list[str]) -> StoredChunk:
    return StoredChunk(
        doc_id=doc_id,
        chunk_index=0,
        payload={
            "doc_id": doc_id,
            "source_path": path,
            "title": title,
            "url": f"https://example.com/{doc_id}",
            "heading_path": ["Policy"],
            "chunk_index": 0,
            "text": text,
            "page": None,
            "content_hash": "h",
            "allowed_groups": groups,
        },
        dense=FakeDenseEmbedder().embed_query(text),
        sparse=FakeSparseEmbedder().embed_query(text),
    )


def make_answerer(llm: FakeLLM, min_score: float = 0.5) -> Answerer:
    qdrant = QdrantClient(":memory:")
    store = ChunkStore(qdrant, "chunks")
    store.ensure_collection(FakeDenseEmbedder.dim)
    store.upsert_chunks(
        [
            chunk("d1", "finance/expenses.md", "Expenses", EXPENSES, ["all"]),
            chunk("d2", "people/offsite.md", "Offsite", OFFSITE, ["all"]),
        ]
    )
    settings = Settings(min_rerank_score=min_score)
    searcher = Searcher(store, FakeDenseEmbedder(), FakeSparseEmbedder(), FakeReranker(), settings)
    return Answerer(searcher, llm, settings)


def sentence(text: str, *citations: tuple[str, str]) -> dict:
    return {"text": text, "citations": [{"source": s, "quote": q} for s, q in citations]}


def tool_output(*sentences: dict, insufficient: bool = False) -> dict:
    return {"insufficient_evidence": insufficient, "sentences": list(sentences)}


DUE = ("S1", "due on the fifth business day")
LATE = ("S1", "reimbursed in the next cycle")
JUNE = ("S2", "every June in a different city")


def test_happy_path_builds_answer_with_numbered_citations() -> None:
    llm = FakeLLM(tool_output(sentence("Reports are due on day five.", DUE)))

    result = make_answerer(llm).answer(QUESTION, ["all"])

    assert not result.abstained
    assert result.answer == "Reports are due on day five. [1]"
    (citation,) = result.citations
    assert citation.n == 1
    assert citation.source_path == "finance/expenses.md"
    assert citation.title == "Expenses"
    assert citation.url == "https://example.com/d1"
    assert citation.heading_path == ["Policy"]
    assert citation.page is None
    assert citation.quote == "due on the fifth business day"
    assert result.dropped_sentences == []
    assert set(result.timings_ms) == {"retrieve", "generate", "verify"}
    assert (result.citations_produced, result.citations_valid) == (1, 1)


def test_prompt_sent_to_llm_contains_labelled_sources_and_question() -> None:
    llm = FakeLLM(tool_output(sentence("Day five.", DUE)))

    make_answerer(llm).answer(QUESTION, ["all"])

    (_, user, tool) = llm.calls[0]
    assert '<source id="S1"' in user and EXPENSES in user
    assert QUESTION in user
    assert tool["name"] == "answer"


def test_citations_are_numbered_by_first_use_and_deduplicated() -> None:
    llm = FakeLLM(
        tool_output(
            sentence("Offsites are in June.", JUNE),
            sentence("Reports are due on day five.", DUE),
            sentence("Late ones wait a cycle.", LATE, JUNE),
        )
    )

    result = make_answerer(llm).answer(QUESTION, ["all"])

    assert result.answer == (
        "Offsites are in June. [1] Reports are due on day five. [2] Late ones wait a cycle. [2][1]"
    )
    assert [(c.n, c.source_path) for c in result.citations] == [
        (1, "people/offsite.md"),
        (2, "finance/expenses.md"),
    ]
    assert result.citations[1].quote == "due on the fifth business day"


def test_two_quotes_from_one_chunk_in_a_sentence_give_one_marker() -> None:
    llm = FakeLLM(tool_output(sentence("Both rules apply.", DUE, LATE)))

    result = make_answerer(llm).answer(QUESTION, ["all"])

    assert result.answer == "Both rules apply. [1]"
    assert len(result.citations) == 1


def test_unsupported_sentence_is_dropped_and_reported() -> None:
    llm = FakeLLM(
        tool_output(
            sentence("Reports are due on day five.", DUE),
            sentence("Reports are paid in two weeks.", ("S1", "paid back within two weeks")),
            sentence("Uncited claim."),
        )
    )

    result = make_answerer(llm).answer(QUESTION, ["all"])

    assert result.answer == "Reports are due on day five. [1]"
    assert [(d.text, d.reasons) for d in result.dropped_sentences] == [
        ("Reports are paid in two weeks.", ["quote_not_found"]),
        ("Uncited claim.", ["no_citations"]),
    ]
    assert (result.citations_produced, result.citations_valid) == (2, 1)


def test_sentence_keeps_only_its_valid_citations() -> None:
    llm = FakeLLM(tool_output(sentence("Day five.", DUE, ("S2", "due on the fifth"), ("S7", "x"))))

    result = make_answerer(llm).answer(QUESTION, ["all"])

    assert result.answer == "Day five. [1]"
    assert [c.source_path for c in result.citations] == ["finance/expenses.md"]
    assert result.dropped_sentences == []
    assert (result.citations_produced, result.citations_valid) == (3, 1)


def test_quote_from_wrong_source_drops_the_sentence() -> None:
    llm = FakeLLM(tool_output(sentence("Offsite is in June.", ("S1", "every June in a city"))))

    result = make_answerer(llm).answer(QUESTION, ["all"])

    assert result.abstain_reason is AbstainReason.NO_SUPPORTED_SENTENCES
    assert result.dropped_sentences[0].reasons == ["quote_not_found"]


def test_abstains_without_calling_llm_when_nothing_is_retrieved() -> None:
    llm = FakeLLM(tool_output())

    result = make_answerer(llm).answer(QUESTION, ["other-group"])

    assert result.abstain_reason is AbstainReason.LOW_RETRIEVAL_SCORE
    assert result.answer is None and result.citations == []
    assert llm.calls == []


def test_abstains_without_calling_llm_when_top_score_is_below_threshold() -> None:
    llm = FakeLLM(tool_output())

    result = make_answerer(llm, min_score=0.9).answer(QUESTION, ["all"])

    assert result.abstain_reason is AbstainReason.LOW_RETRIEVAL_SCORE
    assert llm.calls == []
    assert result.timings_ms["generate"] == 0.0


def test_top_score_equal_to_threshold_is_answered() -> None:
    llm = FakeLLM(tool_output(sentence("Day five.", DUE)))

    result = make_answerer(llm, min_score=0.8).answer(QUESTION, ["all"])

    assert not result.abstained


@pytest.mark.parametrize(
    "response",
    [
        {},
        {"insufficient_evidence": False},
        {"insufficient_evidence": False, "sentences": "text"},
        {"insufficient_evidence": False, "sentences": [{"text": "x"}]},
        {
            "insufficient_evidence": False,
            "sentences": [{"text": "x", "citations": [{"source": 1}]}],
        },
        LLMOutputError("no tool call"),
    ],
)
def test_malformed_llm_output_abstains(response: dict | Exception) -> None:
    result = make_answerer(FakeLLM(response)).answer(QUESTION, ["all"])

    assert result.abstain_reason is AbstainReason.MALFORMED_LLM_OUTPUT
    assert result.answer is None


def test_llm_insufficient_evidence_abstains_even_with_sentences() -> None:
    llm = FakeLLM(tool_output(sentence("Day five.", DUE), insufficient=True))

    result = make_answerer(llm).answer(QUESTION, ["all"])

    assert result.abstain_reason is AbstainReason.LLM_INSUFFICIENT_EVIDENCE
    assert result.answer is None and result.citations == []


def test_no_sentences_abstains_as_unsupported() -> None:
    result = make_answerer(FakeLLM(tool_output())).answer(QUESTION, ["all"])

    assert result.abstain_reason is AbstainReason.NO_SUPPORTED_SENTENCES


def test_llm_transport_errors_propagate() -> None:
    with pytest.raises(TimeoutError):
        make_answerer(FakeLLM(TimeoutError())).answer(QUESTION, ["all"])
