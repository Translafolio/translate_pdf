"""Find which glossary terms occur in a page's text, in any script."""

import re
import unicodedata
from collections.abc import Iterable, Sequence

from ..model.constant import (
    ARABIC_DIACRITICS_PATTERN,
    GLOSSARY_MAX_PAGE_TERMS,
    SPACED_SCRIPT_NAME_PREFIXES,
)
from ..model.glossary_term import GlossaryTerm


def select_page_terms(
    terms: Sequence[GlossaryTerm],
    texts: Iterable[str],
) -> tuple[GlossaryTerm, ...]:
    """Return the terms found in ``texts``, longest first and capped.

    Terms in scripts written without spaces, such as Japanese or Chinese, are
    found even when a column or line break splits them. Korean and Arabic
    terms are found with attached particles or prefixes.
    """
    text = normalize_term_text("\n".join(texts))
    compact_text = "".join(text.split())
    found = [
        term for term in terms if _contains(text, compact_text, term.source_term)
    ]
    found.sort(key=lambda term: (-len(term.source_term), term.source_term))
    return tuple(found[:GLOSSARY_MAX_PAGE_TERMS])


def _contains(text: str, compact_text: str, source_term: str) -> bool:
    term = normalize_term_text(source_term)
    if not term.strip():
        return False
    if not is_spaced_script(term):
        return "".join(term.split()) in compact_text
    words = (re.escape(word) for word in term.split())
    return re.search(r"(?<!\w)" + r"\s+".join(words) + r"(?!\w)", text) is not None


def is_spaced_script(term: str) -> bool:
    """Return whether the term's letters belong to scripts written with spaces."""
    letters = [character for character in term if unicodedata.category(character).startswith("L")]
    return all(
        unicodedata.name(character, "").startswith(SPACED_SCRIPT_NAME_PREFIXES)
        for character in letters
    )


def normalize_term_text(value: str) -> str:
    """Fold width, case and Arabic vowel marks for comparisons."""
    folded = unicodedata.normalize("NFKC", value).casefold()
    return re.sub(ARABIC_DIACRITICS_PATTERN, "", folded)
