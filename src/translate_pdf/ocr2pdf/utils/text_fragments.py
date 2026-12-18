"""Read the styled text runs of a page, from its own text or from OCR lines."""

from itertools import groupby
from math import isclose
from typing import cast

import pymupdf

from ..model.constant import (
    FRAGMENT_ASCENT_RATIO,
    FRAGMENT_DESCENT_RATIO,
    UNREADABLE_CHARACTER,
)
from ..model.inline_formula import InlineFormula
from ..model.metadata import TextSpan
from ..model.native_page_data import NativePageData
from ..model.text_fragment import TextFragment
from ..model.text_glyph import TextGlyph
from .inline_formulas import find_inline_formulas
from .math_letters import read_math_letters


def read_native_fragments(page: pymupdf.Page) -> list[TextFragment]:
    """Return the text runs printed on a page, with ligatures spelled out.

    Each formula inside a sentence is one run of its own.
    """
    glyphs = read_glyphs(page)
    formulas = find_inline_formulas(page, glyphs)
    held = {index: formula for formula in formulas for index in formula.glyphs}
    fragments: list[TextFragment] = []
    written: set[InlineFormula] = set()
    for _, run in groupby(
        range(len(glyphs)), key=lambda index: (glyphs[index].run, held.get(index))
    ):
        indices = list(run)
        formula = held.get(indices[0])
        if formula is None:
            fragments.append(_text_fragment([glyphs[index] for index in indices]))
        elif formula not in written:
            written.add(formula)
            fragments.append(_formula_fragment(formula, glyphs))
    return fragments


def read_glyphs(page: pymupdf.Page) -> list[TextGlyph]:
    """Return the characters printed on a page, with ligatures spelled out."""
    flags = (
        pymupdf.TEXTFLAGS_TEXT & ~pymupdf.TEXT_PRESERVE_LIGATURES
    ) | pymupdf.TEXT_ACCURATE_BBOXES
    data = cast(NativePageData, page.get_text("rawdict", flags=flags))
    glyphs: list[TextGlyph] = []
    run = 0
    for number, block in enumerate(data.get("blocks", [])):
        for line in block.get("lines", []):
            direction = line.get("dir", (1.0, 0.0))
            horizontal = isclose(direction[0], 1.0, abs_tol=0.01)
            for span in line.get("spans", []):
                baseline = None
                for glyph in span["chars"]:
                    # A run may return from a script to the baseline of its line.
                    if baseline is None or (
                        horizontal and abs(glyph["origin"][1] - baseline) > 0.5
                    ):
                        run += 1
                    baseline = glyph["origin"][1]
                    glyphs.append(
                        TextGlyph(
                            # TeX fonts use code 0, which PostgreSQL text cannot hold.
                            glyph["c"].replace("\0", UNREADABLE_CHARACTER),
                            span["font"],
                            span["size"],
                            glyph["bbox"],
                            baseline,
                            run,
                            number,
                            horizontal,
                            span["color"],
                            span["flags"],
                        )
                    )
    return glyphs


def _text_fragment(glyphs: list[TextGlyph]) -> TextFragment:
    first = glyphs[0]
    y0 = min(glyph.bbox[1] for glyph in glyphs)
    y1 = max(glyph.bbox[3] for glyph in glyphs)
    if first.horizontal:
        # Font boxes reserve room above and below the letters; measure the letters.
        y0 = first.baseline - first.size * FRAGMENT_ASCENT_RATIO
        y1 = first.baseline + first.size * FRAGMENT_DESCENT_RATIO
    return TextFragment(
        read_math_letters("".join(glyph.text for glyph in glyphs), glyphs[0].font),
        first.font,
        first.size,
        (
            min(glyph.bbox[0] for glyph in glyphs),
            y0,
            max(glyph.bbox[2] for glyph in glyphs),
            y1,
        ),
        first.baseline,
        first.block,
        first.horizontal,
        color=first.color,
        flags=first.flags,
    )


def _formula_fragment(
    formula: InlineFormula, glyphs: list[TextGlyph]
) -> TextFragment:
    members = [glyphs[index] for index in sorted(formula.glyphs)]
    largest = max(members, key=lambda glyph: glyph.size)
    return TextFragment(
        "".join(glyph.text for glyph in members),
        largest.font,
        largest.size,
        formula.bbox,
        formula.baseline,
        largest.block,
        formula=True,
        color=largest.color,
        flags=largest.flags,
    )


def ocr_fragments(blocks: list[list[TextSpan]]) -> list[TextFragment]:
    """Return recognized lines as fragments; their boxes already hug the letters."""
    return [
        TextFragment(
            span["text"],
            span["font"],
            span["size"],
            span["bbox"],
            span["bbox"][3],
            number,
        )
        for number, block in enumerate(blocks)
        for span in block
        if span["text"].strip()
    ]
