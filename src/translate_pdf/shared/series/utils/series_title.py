"""Normalize titles and turn file names or PDF titles into series guesses."""

import re
import unicodedata

from ..model.constant import (
    SERIES_BRACKETED_PATTERN,
    SERIES_MINIMUM_GUESS_LENGTH,
    SERIES_NUMBERING_PATTERNS,
    SERIES_TAG_PATTERN,
)

_KEPT_CATEGORIES = ("L", "M", "N")


def normalize_series_title(value: str) -> str:
    """Return a comparable form of a title in any script.

    Width variants and letter case are folded, and punctuation or separators
    such as ``_`` and ``-`` become single spaces.
    """
    folded = unicodedata.normalize("NFKC", value).casefold()
    characters = (
        character if unicodedata.category(character).startswith(_KEPT_CATEGORIES) else " "
        for character in folded
    )
    return " ".join("".join(characters).split())


def series_title_guesses(value: str) -> tuple[str, ...]:
    """Return normalized guesses of the series title carried by a name.

    The first guess keeps the whole name. The second drops bracketed tags,
    chapter, volume and page numbers, and language or release tags, so
    ``ONE_PIECE_01`` and ``[Group] One Piece v12 (JP)`` both become
    ``one piece``. Titles containing numbers still match through the first.
    """
    whole = normalize_series_title(value)
    without_brackets = re.sub(SERIES_BRACKETED_PATTERN, " ", unicodedata.normalize("NFKC", value))
    cleaned = normalize_series_title(without_brackets)
    for pattern in SERIES_NUMBERING_PATTERNS:
        cleaned = re.sub(pattern, " ", cleaned)
    cleaned = " ".join(re.sub(SERIES_TAG_PATTERN, " ", cleaned).split())
    guesses: list[str] = []
    for guess in (whole, cleaned):
        if len(guess.replace(" ", "")) >= SERIES_MINIMUM_GUESS_LENGTH and guess not in guesses:
            guesses.append(guess)
    return tuple(guesses)
