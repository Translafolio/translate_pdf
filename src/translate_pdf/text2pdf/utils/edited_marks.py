"""Give text that a person edited the marks of the translation it replaces."""

import re
from difflib import SequenceMatcher
from itertools import accumulate

from ...shared.document.utils.text_markup import FORMULA_MARK, STYLE_TAG, plain_text

_WORD = re.compile(r"\w+|\W")
# Where a mark begins and ends in the plain text, and what is written there.
type _MarkedRange = tuple[int, int, str, str]


def restore_marks(marked: str, edited: str) -> str:
    """Return ``edited`` with the marks of ``marked`` around the text that is unchanged.

    So formulas stay copies of their printed form, and words keep their style. Style
    tags in ``edited`` stay, but formula marks are only taken from ``marked``.
    """
    edited = FORMULA_MARK.sub(lambda match: match["text"], edited)
    plain, ranges = _read_marks(marked)
    if edited.strip() == plain.strip():
        return marked
    before: list[tuple[int, str]] = []
    after: list[tuple[int, str]] = []
    unchanged = _unchanged_parts(plain, edited)
    for start, end, opening, closing in ranges:
        moved = next(
            (
                new - old
                for old, new, length in unchanged
                if old <= start < end <= old + length
            ),
            None,
        )
        if moved is not None:
            before.append((start + moved, opening))
            after.append((end + moved, closing))
    # Inner marks are read first, so of those that begin together they come last.
    openings: dict[int, str] = {}
    closings: dict[int, str] = {}
    for place, mark in before:
        openings[place] = mark + openings.get(place, "")
    for place, mark in after:
        closings[place] = closings.get(place, "") + mark
    return "".join(
        closings.get(place, "") + openings.get(place, "") + edited[place : place + 1]
        for place in range(len(edited) + 1)
    )


def _read_marks(marked: str) -> tuple[str, list[_MarkedRange]]:
    """Return the plain text and its marks, with inner ones before those around them."""
    plain = ""
    ranges: list[_MarkedRange] = []
    opened: list[tuple[str, int]] = []
    position = 0
    pattern = re.compile(f"{FORMULA_MARK.pattern}|{STYLE_TAG.pattern}", re.DOTALL)
    for match in pattern.finditer(marked):
        plain += marked[position : match.start()]
        position = match.end()
        if match["text"] is not None:
            text = plain_text(match["text"])
            opening = marked[match.start() : match.start("text")]
            ranges.append((len(plain), len(plain) + len(text), opening, "</formula>"))
            plain += text
        elif not match[0].startswith("</"):
            opened.append((match[0], len(plain)))
        elif opened and opened[-1][0] == match[0].replace("/", ""):
            opening, start = opened.pop()
            ranges.append((start, len(plain), opening, match[0]))
    return plain + marked[position:], ranges


def _unchanged_parts(old: str, new: str) -> list[tuple[int, int, int]]:
    """Return where each run of equal words begins in both texts, and its length."""
    old_words, new_words = _WORD.findall(old), _WORD.findall(new)
    old_starts = list(accumulate(map(len, old_words), initial=0))
    new_starts = list(accumulate(map(len, new_words), initial=0))
    return [
        (
            old_starts[match.a],
            new_starts[match.b],
            old_starts[match.a + match.size] - old_starts[match.a],
        )
        for match in SequenceMatcher(None, old_words, new_words).get_matching_blocks()
    ]
