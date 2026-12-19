"""Keep formulas, links and the like out of reach of the translation model."""

import re

from ...shared.document.model.constant import FORMULA_MARK_PATTERN
from ...shared.document.utils.text_markup import STYLE_TAG
from ..model.constant import (
    MATH_FILLER_PATTERN,
    MATH_LETTERS,
    MATH_SYMBOLS,
    ORDINAL_SCRIPT_PATTERN,
    PROTECTED_MARK_PATTERN,
    PROTECTED_TEXT_PATTERN,
)

_OPENING = "([{"
_CLOSING = ")]}"
_MARK = re.compile(PROTECTED_MARK_PATTERN)
_WORD = re.compile(r"[^\W\d_]{2,}")
# Styled text without a word is a variable or a product of them, such as "dG".
_VARIABLE = (
    r"<(?P<style>[bi])>(?:(?!</?[bi]>|[^\W\d_]{3}|[^\W\d_][^\W\d_A-Z]).)+</(?P=style)>"
)
_PART = re.compile(
    rf"(?P<copy>{PROTECTED_TEXT_PATTERN})"
    rf"|(?P<word>{ORDINAL_SCRIPT_PATTERN})"
    rf"|(?P<math>{FORMULA_MARK_PATTERN}|<(?P<script>sub|sup)>.*?</(?P=script)>"
    rf"|{_VARIABLE}|[{MATH_SYMBOLS}{MATH_LETTERS}])"
    rf"|(?P<tag>{STYLE_TAG.pattern})"
    rf"|(?P<filler>{MATH_FILLER_PATTERN})",
    re.DOTALL,
)

_KINDS = ("copy", "word", "math", "tag", "filler")

type Part = tuple[str, int, int]


def protect_text(text: str, protected: dict[str, str]) -> str:
    """Return text with marks for what must not change, adding them to ``protected``."""
    result = ""
    position = 0
    for start, end in _protected_ranges(text):
        mark = f"{{v{len(protected) + 1}}}"
        protected[mark] = text[start:end]
        result += text[position:start] + mark
        position = end
    return result + text[position:]


def restore_text(text: str, protected: dict[str, str]) -> str:
    """Return a translation with the source text of each mark."""
    tags = STYLE_TAG.findall(text)
    if sorted(tag for closing, tag in tags if closing) != sorted(
        tag for closing, tag in tags if not closing
    ):
        # A tag without its pair would set the rest of the block in its style.
        text = STYLE_TAG.sub("", text)
    return _MARK.sub(
        lambda match: protected.get(f"{{v{match[1]}}}", match.group()), text
    )


def read_marks(text: str) -> list[str]:
    """Return the marks of a text in order, written the way they were given."""
    return [f"{{v{number}}}" for number in _MARK.findall(text)]


def has_words(text: str) -> bool:
    """Return whether a protected text leaves anything to translate."""
    visible = STYLE_TAG.sub("", _MARK.sub(" ", text))
    return _WORD.search(visible) is not None


def _protected_ranges(text: str) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    run: list[Part] = []
    for match in _PART.finditer(text):
        kind = next(name for name in _KINDS if match[name])
        if run and (kind in {"copy", "word", "tag"} or text[run[-1][2] : match.start()].strip()):
            ranges += _formula_ranges(text, run)
            run = []
        if kind == "copy":
            ranges.append(match.span())
        elif kind not in {"word", "tag"}:
            run.append((kind, *match.span()))
    return ranges + _formula_ranges(text, run)


def _formula_ranges(text: str, run: list[Part]) -> list[tuple[int, int]]:
    """Return the formulas in a run of symbols, without the punctuation around them."""
    ranges: list[tuple[int, int]] = []
    for part in _split_at_open_brackets(text, run):
        while part and part[0][0] == "filler" and text[part[0][1]] in ",'":
            part = part[1:]
        while part and part[-1][0] == "filler" and text[part[-1][1]] in ",'":
            part = part[:-1]
        if any(kind == "math" for kind, _, _ in part):
            ranges.append((part[0][1], part[-1][2]))
    return ranges


def _split_at_open_brackets(text: str, run: list[Part]) -> list[list[Part]]:
    """Split a run at each bracket whose pair is outside of it."""
    opened: list[int] = []
    unpaired: set[int] = set()
    for index, (kind, start, _) in enumerate(run):
        if kind != "filler":
            continue
        if text[start] in _OPENING:
            opened.append(index)
        elif text[start] in _CLOSING:
            # Half-open intervals pair a square bracket with a round one.
            if opened:
                opened.pop()
            else:
                unpaired.add(index)
    unpaired.update(opened)
    parts: list[list[Part]] = [[]]
    for index, part in enumerate(run):
        if index in unpaired:
            parts.append([])
        else:
            parts[-1].append(part)
    return parts
