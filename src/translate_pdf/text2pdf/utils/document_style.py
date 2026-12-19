"""Describe the blocks of a document page in the style of their source."""

import re
from collections import Counter
from collections.abc import Callable
from itertools import pairwise
from statistics import median

import pymupdf

from ...ocr2pdf.model.constant import CODE_FONT_PATTERN, SCRIPT_MAXIMUM_SIZE_RATIO
from ...ocr2pdf.model.metadata import PageMetadata, TextMetadata
from ...ocr2pdf.model.text_fragment import TextFragment
from ...ocr2pdf.model.text_region_kind import TextRegionKind
from ...shared.document.utils.font_style import is_bold_font, is_italic_font
from ..model.constant import (
    DEFAULT_FONT_SIZE,
    DOCUMENT_ALIGNMENT_TOLERANCE,
    DOCUMENT_CAPITAL_RATIO,
    DOCUMENT_JUSTIFIED_MINIMUM_SHARE,
    DOCUMENT_LINE_HEIGHT,
    DOCUMENT_MAXIMUM_LINE_HEIGHT,
    DOCUMENT_MINIMUM_LINE_HEIGHT,
    DOCUMENT_SANS_FONT_PATTERN,
)
from ..model.document_block import DocumentBlock

type Box = tuple[float, float, float, float]

_MONOSPACE = re.compile(CODE_FONT_PATTERN, re.IGNORECASE)
_SANS = re.compile(DOCUMENT_SANS_FONT_PATTERN, re.IGNORECASE)


def span_box(span: TextMetadata) -> Box:
    box = span.bounding_box
    return box.x, box.y, box.x + box.width, box.y + box.height


def describe_block(
    span_id: int,
    ocr_page: PageMetadata,
    text: str,
    fragments: list[TextFragment],
    page_rect: pymupdf.Rect,
) -> DocumentBlock:
    """Return a block with the style its source has in ``fragments``.

    Scanned pages have no fragments, so their style comes from the block alone.
    """
    span = ocr_page.text[span_id]
    box = span_box(span)
    size = _read_size(span.font_size)
    visible = [item for item in fragments if item.text.strip() and not item.formula]
    rows = _rows(visible, size)
    if span.kind in {TextRegionKind.TITLE, TextRegionKind.HEADING}:
        # Small capitals report the size of a smaller font.
        size = max([size, *(item.size for item in visible)])
    baselines = [median(item.baseline for item in row) for row in rows]
    pitches = [lower - upper for upper, lower in pairwise(baselines)]
    edges = [
        (min(item.bbox[0] for item in row), max(item.bbox[2] for item in row))
        for row in rows
    ]
    alignment = _alignment(edges, box, ocr_page, span_id, page_rect)
    first_shift = _first_row_shift(edges) if alignment in {"left", "justify"} else 0.0
    return DocumentBlock(
        span_id=span_id,
        kind=span.kind,
        text=text,
        bbox=box,
        baseline=baselines[0] if baselines else box[1] + size * DOCUMENT_CAPITAL_RATIO,
        rows=len(rows) or max(1, round((box[3] - box[1]) / (size * 1.2))),
        size=size,
        line_height=min(
            max(median(pitches) / size, DOCUMENT_MINIMUM_LINE_HEIGHT),
            DOCUMENT_MAXIMUM_LINE_HEIGHT,
        )
        if pitches
        else DOCUMENT_LINE_HEIGHT,
        family=_family(span.font_family, visible),
        bold=_dominates(visible, lambda item: is_bold_font(item.font, item.flags)),
        italic=_dominates(
            visible, lambda item: is_italic_font(item.font, item.flags)
        ),
        color=_color(visible),
        alignment=alignment,
        indent=max(0.0, first_shift),
        hanging=max(0.0, -first_shift),
    )


def _read_size(font_size: str) -> float:
    try:
        size = float(font_size.removesuffix("px"))
    except ValueError:
        return DEFAULT_FONT_SIZE
    return size if size > 0 else DEFAULT_FONT_SIZE


def _rows(visible: list[TextFragment], size: float) -> list[list[TextFragment]]:
    rows: list[list[TextFragment]] = []
    for fragment in sorted(visible, key=lambda item: item.baseline):
        if fragment.size <= size * SCRIPT_MAXIMUM_SIZE_RATIO:
            continue
        if rows and fragment.baseline - rows[-1][0].baseline <= size * 0.4:
            rows[-1].append(fragment)
        else:
            rows.append([fragment])
    return rows


def _alignment(
    edges: list[tuple[float, float]],
    box: Box,
    ocr_page: PageMetadata,
    span_id: int,
    page_rect: pymupdf.Rect,
) -> str:
    tolerance = DOCUMENT_ALIGNMENT_TOLERANCE
    if len(edges) < 2:
        return "center" if _is_centered(box, ocr_page, span_id, page_rect) else "left"
    lefts = [left for left, _ in edges]
    centers = [(left + right) / 2 for left, right in edges]
    if (
        max(lefts) - min(lefts) > tolerance
        and max(centers) - min(centers) <= tolerance
    ):
        return "center"
    full = [right for _, right in edges[:-1]]
    aligned = sum(right >= box[2] - tolerance for right in full)
    if len(full) > 1 and aligned >= len(full) * DOCUMENT_JUSTIFIED_MINIMUM_SHARE:
        return "justify"
    return "left"


def _is_centered(
    box: Box, ocr_page: PageMetadata, span_id: int, page_rect: pymupdf.Rect
) -> bool:
    """Return whether a lone row stands in the middle of its column or page."""
    center = (box[0] + box[2]) / 2
    columns = [
        span_box(span)
        for index, span in enumerate(ocr_page.text)
        if index != span_id and span.bounding_box.height > box[3] - box[1] + 2
    ]
    around = [item for item in columns if item[0] <= box[0] and box[2] <= item[2]]
    holders: list[Box] = around or [
        (page_rect.x0, page_rect.y0, page_rect.x1, page_rect.y1)
    ]
    return any(
        abs(center - (left + right) / 2) <= DOCUMENT_ALIGNMENT_TOLERANCE
        and box[0] - left > DOCUMENT_ALIGNMENT_TOLERANCE * 3
        for left, _, right, _ in holders
    )


def _first_row_shift(edges: list[tuple[float, float]]) -> float:
    """Return how far the first row starts to the right of the others."""
    if len(edges) < 2:
        return 0.0
    shift = edges[0][0] - median(left for left, _ in edges[1:])
    return shift if abs(shift) > DOCUMENT_ALIGNMENT_TOLERANCE else 0.0


def _family(font: str | None, visible: list[TextFragment]) -> str:
    name = font or ""
    if _MONOSPACE.search(name) or _dominates(
        visible, lambda item: bool(item.flags & pymupdf.TEXT_FONT_MONOSPACED)
    ):
        return "monospace"
    return "sans-serif" if _SANS.search(name) else "serif"


def _dominates(
    visible: list[TextFragment], test: Callable[[TextFragment], bool]
) -> bool:
    total = sum(len(item.text) for item in visible)
    return sum(len(item.text) for item in visible if test(item)) * 2 > total


def _color(visible: list[TextFragment]) -> str:
    colors: Counter[int] = Counter()
    for item in visible:
        colors[item.color] += len(item.text)
    return f"#{colors.most_common(1)[0][0]:06x}" if colors else "#000000"
