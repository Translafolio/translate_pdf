"""Prepare translated text for the shape it is set in."""

import re

from ..model.constant import LETTERING_ATTACHED_LINE_PATTERN
from .box_font_size import uses_non_latin_script

_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
_ATTACHED_LINE = re.compile(LETTERING_ATTACHED_LINE_PATTERN)


def reflow_lines(text: str) -> str:
    """Join the lines of each paragraph so the text wraps to its own box.

    Translations repeat the line breaks of the source, which mark where its
    columns ended and mean nothing for a box of another shape. Blank lines stay.
    """
    return "\n".join(
        _join_lines(paragraph)
        for paragraph in _PARAGRAPH_BREAK.split(text)
        if paragraph.strip()
    )


def _join_lines(paragraph: str) -> str:
    joined = ""
    for line in (line.strip() for line in paragraph.splitlines()):
        if not line:
            continue
        # A line of only "!!!" belongs to the word before it.
        attached = not joined or _ATTACHED_LINE.fullmatch(line)
        joined += line if attached or not _needs_space(joined, line) else f" {line}"
    return joined


def _needs_space(previous: str, line: str) -> bool:
    """Return whether the script at the break separates words with spaces."""
    return not (_is_unspaced(previous[-1]) and _is_unspaced(line[0]))


def _is_unspaced(character: str) -> bool:
    codepoint = ord(character)
    if 0xAC00 <= codepoint <= 0xD7AF:
        # Korean is written with spaces between words.
        return False
    return (
        0x2E80 <= codepoint <= 0x9FFF
        or 0xF900 <= codepoint <= 0xFAFF
        or 0xFF00 <= codepoint <= 0xFFEF
    )


def lettering_line_height(text: str, line_height: float) -> float | None:
    """Return ``line_height`` for Latin text, else None for the font's own spacing.

    Fonts reserve room for tall scripts, so plain Latin lines come out loose.
    """
    return None if uses_non_latin_script(text) else line_height
