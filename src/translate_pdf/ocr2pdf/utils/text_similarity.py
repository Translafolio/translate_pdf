"""Compare readings of the same text made by different readers."""

import unicodedata
from difflib import SequenceMatcher


def compact_text(text: str) -> str:
    """Return the text without spaces and with width variants unified."""
    return "".join(unicodedata.normalize("NFKC", text).split())


def repeated_share(text: str, other: str) -> float:
    """Return how much of a text also appears, in the same order, in another."""
    first, second = compact_text(text), compact_text(other)
    if not first or not second:
        return 0.0
    blocks = SequenceMatcher(None, first, second, autojunk=False).get_matching_blocks()
    return sum(block.size for block in blocks) / len(first)


def letter_count(text: str) -> int:
    """Return the number of letters and digits, without punctuation and spaces."""
    return sum(character.isalnum() for character in compact_text(text))
