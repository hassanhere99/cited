import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from rapidfuzz import fuzz

FUZZY_THRESHOLD = 90
MIN_QUOTE_WORDS = 3

_QUOTES = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
    }
)
_DASHES = str.maketrans(dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2015\u2212", "-"))
_MARKDOWN = str.maketrans("", "", "*_`")
_SPACE = re.compile(r"\s+")


class Reason(StrEnum):
    OK_EXACT = "ok_exact"
    OK_FUZZY = "ok_fuzzy"
    UNKNOWN_SOURCE = "unknown_source"
    QUOTE_NOT_FOUND = "quote_not_found"
    QUOTE_TOO_SHORT = "quote_too_short"


@dataclass(frozen=True)
class CitationCheck:
    source: str
    quote: str
    reason: Reason

    @property
    def valid(self) -> bool:
        return self.reason in (Reason.OK_EXACT, Reason.OK_FUZZY)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = text.translate(_QUOTES).translate(_DASHES).translate(_MARKDOWN)
    return _SPACE.sub(" ", text).strip()


def verify_citation(source: str, quote: str, sources: Mapping[str, str]) -> CitationCheck:
    """Check that `quote` really appears in the text of the source it is attributed to.

    Quotes under MIN_QUOTE_WORDS words are rejected: "the policy" appears in almost any
    passage, so it proves nothing about support.
    """
    if source not in sources:
        return CitationCheck(source, quote, Reason.UNKNOWN_SOURCE)
    wanted = normalize(quote)
    if len(wanted.split()) < MIN_QUOTE_WORDS:
        return CitationCheck(source, quote, Reason.QUOTE_TOO_SHORT)
    text = normalize(sources[source])
    if wanted in text:
        return CitationCheck(source, quote, Reason.OK_EXACT)
    if _fuzzy_match(wanted, text):
        return CitationCheck(source, quote, Reason.OK_FUZZY)
    return CitationCheck(source, quote, Reason.QUOTE_NOT_FOUND)


def _fuzzy_match(wanted: str, text: str) -> bool:
    # A quote longer than the source would score 100 against the whole source
    # however much invented text it adds, so it is never a match.
    if len(wanted) > len(text):
        return False
    return fuzz.partial_ratio(wanted, text) >= FUZZY_THRESHOLD
