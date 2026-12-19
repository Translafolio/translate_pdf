"""Tell the style of a run of text from its font."""

import re

import pymupdf

from ..model.constant import (
    BOLD_FONT_PATTERN,
    ITALIC_FONT_PATTERN,
    SYMBOL_FONT_PATTERN,
    VARIABLE_FONT_PATTERN,
)

_BOLD = re.compile(BOLD_FONT_PATTERN, re.IGNORECASE)
_ITALIC = re.compile(ITALIC_FONT_PATTERN, re.IGNORECASE)
_SYMBOL = re.compile(SYMBOL_FONT_PATTERN, re.IGNORECASE)
_VARIABLE = re.compile(VARIABLE_FONT_PATTERN, re.IGNORECASE)


def is_bold_font(font: str, flags: int) -> bool:
    if _SYMBOL.search(font):
        return False
    return bool(flags & pymupdf.TEXT_FONT_BOLD) or _BOLD.search(font) is not None


def is_italic_font(font: str, flags: int) -> bool:
    if _SYMBOL.search(font):
        return False
    return bool(flags & pymupdf.TEXT_FONT_ITALIC) or _ITALIC.search(font) is not None


def is_variable_font(font: str) -> bool:
    """Return whether a font sets the variables of formulas."""
    return _VARIABLE.search(font) is not None
