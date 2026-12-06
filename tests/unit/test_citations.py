import pytest
from rapidfuzz import fuzz

from cited.generation.citations import Reason, normalize, verify_citation

S1 = (
    "Expense reports are due on the fifth business day of each month. "
    "Late reports are reimbursed in the next cycle, unless the finance team "
    "approves an exception in writing."
)
S2 = "Our offsite happens every June in a different city, chosen by a vote of the whole team."
SOURCES = {"S1": S1, "S2": S2}


def check(source: str, quote: str, sources: dict[str, str] = SOURCES) -> Reason:
    return verify_citation(source, quote, sources).reason


def test_exact_quote_is_valid() -> None:
    result = verify_citation("S1", "due on the fifth business day", SOURCES)

    assert result.valid
    assert result.reason is Reason.OK_EXACT


@pytest.mark.parametrize(
    "quote",
    [
        "DUE ON THE FIFTH BUSINESS DAY",
        "due   on the\nfifth\tbusiness day",
        "  due on the fifth business day  ",
    ],
)
def test_case_and_whitespace_differences_are_exact_matches(quote: str) -> None:
    assert check("S1", quote) is Reason.OK_EXACT


def test_curly_quotes_and_dashes_match_straight_ones() -> None:
    sources = {"S1": 'It\'s a "low-price" policy - not a discount.'}

    assert check("S1", "It’s a “low‑price” policy – not", sources) is (Reason.OK_EXACT)
    assert check("S1", 'It\'s a "low‐price" policy — not', sources) is Reason.OK_EXACT


def test_straight_quote_matches_curly_source() -> None:
    sources = {"S1": "We don’t ship “fast”, we ship right."}

    assert check("S1", 'We don\'t ship "fast", we ship', sources) is Reason.OK_EXACT


def test_markdown_in_source_is_ignored() -> None:
    sources = {"S1": "Reports are **due on the `fifth`** business _day_ of the month."}

    assert check("S1", "due on the fifth business day", sources) is Reason.OK_EXACT


def test_markdown_in_quote_is_ignored() -> None:
    assert check("S1", "**due on the fifth** business day") is Reason.OK_EXACT


def test_nfkc_compatibility_forms_match() -> None:
    sources = {"S1": "The ﬁnal report is due"}

    assert check("S1", "the final report is due", sources) is Reason.OK_EXACT


def test_near_verbatim_quote_with_a_small_slip_is_fuzzy_valid() -> None:
    quote = "expense reports are due on the 5th business day of the month"

    assert normalize(quote) not in normalize(S1)
    assert check("S1", quote) is Reason.OK_FUZZY


def test_paraphrase_is_rejected() -> None:
    quote = "Reports must be submitted before the fifth working day each month"

    assert fuzz.partial_ratio(normalize(quote), normalize(S1)) < 90
    assert check("S1", quote) is Reason.QUOTE_NOT_FOUND


def test_fabricated_quote_is_rejected() -> None:
    assert check("S1", "Expenses get paid back within two weeks of filing a claim") is (
        Reason.QUOTE_NOT_FOUND
    )


def test_quote_padded_with_invented_text_is_rejected() -> None:
    quote = S1 + " Employees may also expense one personal holiday per year."

    assert check("S1", quote) is Reason.QUOTE_NOT_FOUND


def test_unknown_source_is_rejected_even_if_quote_exists_elsewhere() -> None:
    assert check("S9", "due on the fifth business day") is Reason.UNKNOWN_SOURCE
    assert check("s1", "due on the fifth business day") is Reason.UNKNOWN_SOURCE


def test_quote_from_s2_attributed_to_s1_is_rejected() -> None:
    quote = "happens every June in a different city"

    assert check("S2", quote) is Reason.OK_EXACT
    assert check("S1", quote) is Reason.QUOTE_NOT_FOUND


@pytest.mark.parametrize("quote", ["", "   ", "\n", "**", "``"])
def test_empty_quote_is_rejected(quote: str) -> None:
    assert check("S1", quote) is Reason.QUOTE_NOT_FOUND


def test_short_quote_must_match_exactly() -> None:
    quote = "reprts are"

    assert fuzz.partial_ratio(normalize(quote), normalize(S1)) >= 90
    assert check("S1", quote) is Reason.QUOTE_NOT_FOUND
    assert check("S1", "reports are") is Reason.OK_EXACT


def test_three_word_quote_may_match_fuzzily() -> None:
    assert check("S1", "reprts are due") is Reason.OK_FUZZY


def test_normalize_collapses_and_strips() -> None:
    assert normalize("  *Hello* “World” — `x`_y  ") == 'hello "world" - xy'
