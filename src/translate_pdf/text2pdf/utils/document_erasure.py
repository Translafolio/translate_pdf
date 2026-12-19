"""Remove the source text of document blocks, leaving drawings and pictures."""

from itertools import groupby

import pymupdf

from ...ocr2pdf.model.text_fragment import TextFragment
from ...ocr2pdf.model.text_glyph import TextGlyph
from ...ocr2pdf.utils.inline_formulas import ink_box
from ...ocr2pdf.utils.text_fragments import read_glyphs
from ..model.constant import DOCUMENT_FORMULA_MARGIN

type Box = tuple[float, float, float, float]


def erase_native_blocks(
    page: pymupdf.Page, blocks: list[tuple[Box, list[TextFragment]]]
) -> list[Box]:
    """Remove the text of each block, its inline formulas and its underlines.

    Returns the places of other signs that went with them. Symbol fonts give some
    signs, such as hats and brackets, a box that reaches into the rows below, and a
    redaction removes every character whose box it touches.
    """
    margin = DOCUMENT_FORMULA_MARGIN
    fragments = [item for _, items in blocks for item in items]
    others = _other_signs(read_glyphs(page), fragments)
    rects = [
        pymupdf.Rect(item.bbox) + (-margin, -margin, margin, margin)
        for item in fragments
        if item.formula
    ]
    for _, items in blocks:
        rects += _row_strips([item for item in items if not item.formula])
    for drawing in page.get_cdrawings():
        x0, y0, x1, y1 = drawing["rect"]
        if y1 - y0 <= 1 and any(
            left - 1 <= x0 and x1 <= right + 1 and top <= y0 and y1 <= bottom
            for (left, top, right, bottom), _ in blocks
        ):
            rects.append(pymupdf.Rect(x0 - 0.2, y0 - 0.2, x1 + 0.2, y1 + 0.2))
    for rect in rects:
        page.add_redact_annot(rect, fill=(), cross_out=False)
    page.apply_redactions(
        images=pymupdf.PDF_REDACT_IMAGE_NONE,
        graphics=pymupdf.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED,
        text=pymupdf.PDF_REDACT_TEXT_REMOVE,
    )
    left_over = {_place(glyph) for glyph in read_glyphs(page)}
    return [ink_box(glyph) for glyph in others if _place(glyph) not in left_over]


def _place(glyph: TextGlyph) -> tuple[str, int, int]:
    return glyph.text, round(glyph.bbox[0]), round(glyph.baseline)


def _other_signs(
    glyphs: list[TextGlyph], fragments: list[TextFragment]
) -> list[TextGlyph]:
    """Return the characters of a page that do not belong to some runs of text."""
    rows: dict[int, list[TextFragment]] = {}
    for item in fragments:
        # The characters of a formula stand on several baselines.
        top = item.bbox[1] if item.formula or not item.horizontal else item.baseline
        bottom = item.bbox[3] if item.formula or not item.horizontal else item.baseline
        for row in range(round(top) - 1, round(bottom) + 2):
            rows.setdefault(row, []).append(item)
    return [
        glyph
        for glyph in glyphs
        if glyph.text.strip()
        and not any(
            item.bbox[0] - 0.5 <= (glyph.bbox[0] + glyph.bbox[2]) / 2 <= item.bbox[2] + 0.5
            for item in rows.get(round(glyph.baseline), [])
        )
    ]


def _row_strips(fragments: list[TextFragment]) -> list[pymupdf.Rect]:
    """Return strips through the middle of the letters of each row.

    Thin strips keep clear of the boxes of the characters above and below.
    """
    visible = sorted(
        (item for item in fragments if item.text.strip()),
        key=lambda item: (round(item.baseline), item.bbox[0]),
    )
    strips: list[pymupdf.Rect] = []
    for _, group in groupby(visible, key=lambda item: round(item.baseline)):
        row = list(group)
        size = max(item.size for item in row)
        left = min(item.bbox[0] for item in row)
        right = max(item.bbox[2] for item in row)
        inset = min(0.5, (right - left) / 4)
        baseline = row[0].baseline
        strips.append(
            pymupdf.Rect(
                left + inset, baseline - size * 0.3, right - inset, baseline - size * 0.1
            )
            if row[0].horizontal
            else pymupdf.Rect(
                left,
                min(item.bbox[1] for item in row),
                right,
                max(item.bbox[3] for item in row),
            )
        )
    return strips
