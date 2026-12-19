"""Read and write the marks kept in the text of a document block."""

import re

from ..model.constant import FORMULA_MARK_PATTERN, STYLE_TAGS
from ..model.formula_mark import FormulaMark

FORMULA_MARK = re.compile(FORMULA_MARK_PATTERN, re.DOTALL)
STYLE_TAG = re.compile(rf"<(/?)({'|'.join(STYLE_TAGS)})>")


def write_formula_mark(mark: FormulaMark) -> str:
    box = ",".join(f"{value:.2f}" for value in mark.bbox)
    return f'<formula box="{box}" baseline="{mark.baseline:.2f}">{mark.text}</formula>'


def read_formula_mark(match: re.Match[str]) -> FormulaMark:
    x0, y0, x1, y1 = (float(value) for value in match["box"].split(","))
    return FormulaMark((x0, y0, x1, y1), float(match["baseline"]), match["text"])


def formula_marks(text: str) -> list[FormulaMark]:
    """Return the inline formulas of a text, in reading order."""
    return [read_formula_mark(match) for match in FORMULA_MARK.finditer(text)]


def plain_text(text: str) -> str:
    """Return text without its marks, as it reads on the page."""
    return STYLE_TAG.sub("", FORMULA_MARK.sub(lambda match: match["text"], text))
