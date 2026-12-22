"""Write the text blocks of a page as plain text that a person can copy."""

from dataclasses import replace

from ...shared.document.utils.text_markup import plain_text
from ..model.constant import (
    COPIED_LINE_MAXIMUM_PITCH_RATIO,
    COPIED_LINE_MAXIMUM_THICKNESS_RATIO,
    COPIED_LINE_MINIMUM_SIZE_RATIO,
    COPIED_UPRIGHT_CHARACTERS_LIMIT,
    DOCUMENT_REGION_KINDS,
    LINE_SPAN_MAXIMUM_GAP_RATIO,
)
from ..model.metadata import (
    BoundingBox,
    PageMetadata,
    TextMetadata,
    TextSpan,
)
from ..model.text_region_kind import TextRegionKind
from .metadata import extract_text_metadata
from .paragraphs import has_wide_characters
from .vertical_text import is_vertical_page, read_vertical_page

_BLOCK_BREAK = "\n\n"
_LINE_BREAK = "\n"
_CELL_BREAK = "\t"
_WORD_BREAK = " "
_ROW_SEPARATORS = frozenset({_CELL_BREAK, _WORD_BREAK})
# Text that is already printed as it reads. It may hold tags of its own, as in a listing.
_UNMARKED_KINDS = frozenset({TextRegionKind.CODE, TextRegionKind.FORMULA})
# Blocks that hold one cell or label each.
_CELL_KINDS = frozenset({TextRegionKind.TABLE, TextRegionKind.FIGURE})
# Blocks that follow each other without a blank line, however far apart they are.
_LINED_KINDS = frozenset(
    {TextRegionKind.TABLE, TextRegionKind.LIST_ITEM, TextRegionKind.REFERENCE}
)
# Blocks that may be single lines or cells of a larger one. Of the others, such as
# headings and all regions of a vision model, each stands on its own.
_JOINED_KINDS = _CELL_KINDS | _LINED_KINDS | {None, TextRegionKind.PARAGRAPH}


def build_plain_page_text(page: PageMetadata) -> str:
    """Return a page's text in reading order, with a blank line between blocks.

    Engines that find no blocks return printed lines, which are put together again
    by where they stand. The cells of a table row are separated by tabs.
    """
    text = ""
    previous: TextMetadata | None = None
    for span in _read_vertical_text(page.text):
        content = _plain_span_text(span)
        if not content:
            continue
        if previous is not None:
            separator = _separator(previous, span)
            text += separator
            if separator in _ROW_SEPARATORS:
                span = _join_row(previous, span)
        text += content
        previous = span
    return text


def _read_vertical_text(spans: list[TextMetadata]) -> list[TextMetadata]:
    """Order the columns of a vertically written page, each as one line.

    Some files print such text one character at a time, which reads as many lines.
    """
    if any(span.kind is not None for span in spans):
        return spans
    if len(spans) > COPIED_UPRIGHT_CHARACTERS_LIMIT:
        return spans
    lines = _join_upright_characters(spans)
    if not is_vertical_page(lines):
        return spans
    return extract_text_metadata(read_vertical_page(lines))


def _join_upright_characters(spans: list[TextMetadata]) -> list[TextSpan]:
    lines: list[TextSpan] = []
    columns: list[TextSpan] = []
    for span in sorted(spans, key=lambda item: item.bounding_box.y):
        box, size = span.bounding_box, _font_size(span)
        line: TextSpan = {
            "text": span.text.strip(),
            "font": span.font_family or "",
            "size": size,
            "bbox": (box.x, box.y, _right(span), box.y + box.height),
        }
        # Two of them are a number, or a character and its punctuation mark.
        upright = 1 <= len(line["text"]) <= 2
        above = next(
            (
                column
                for column in columns
                if upright
                and abs(column["bbox"][0] - box.x) <= size / 2
                and abs(column["size"] - size) <= size / 4
                and -size / 2 <= box.y - column["bbox"][3] <= size / 2
            ),
            None,
        )
        if above is not None:
            x0, y0, x1, _ = above["bbox"]
            above["text"] += line["text"]
            above["bbox"] = (min(x0, box.x), y0, max(x1, _right(span)), line["bbox"][3])
            continue
        lines.append(line)
        if upright:
            columns.append(line)
    return lines


def _plain_span_text(span: TextMetadata) -> str:
    # Only the blocks of a document page carry marks for styles and formulas.
    marked = span.kind in DOCUMENT_REGION_KINDS and span.kind not in _UNMARKED_KINDS
    return (plain_text(span.text) if marked else span.text).strip()


def _separator(previous: TextMetadata, span: TextMetadata) -> str:
    kind = span.kind
    if kind is not previous.kind or kind not in _JOINED_KINDS:
        return _BLOCK_BREAK
    size = max(_font_size(previous), _font_size(span))
    if _is_same_row(previous, span, size):
        gap = span.bounding_box.x - _right(previous)
        divided = kind in _CELL_KINDS or gap > size * LINE_SPAN_MAXIMUM_GAP_RATIO
        return _CELL_BREAK if divided else _WORD_BREAK
    if kind in _LINED_KINDS:
        return _LINE_BREAK
    if _is_next_line(previous, span, size) or _is_next_column(previous, span, size):
        return _LINE_BREAK
    return _BLOCK_BREAK


def _join_row(previous: TextMetadata, span: TextMetadata) -> TextMetadata:
    """Return a part of a printed line with the box of all of it up to there."""
    first, second = previous.bounding_box, span.bounding_box
    x, y = min(first.x, second.x), min(first.y, second.y)
    bottom = max(first.y + first.height, second.y + second.height)
    right = max(_right(previous), _right(span))
    return replace(span, bounding_box=BoundingBox(x, y, right - x, bottom - y))


def _is_same_row(previous: TextMetadata, span: TextMetadata, size: float) -> bool:
    first, second = previous.bounding_box, span.bounding_box
    return (
        max(first.height, second.height) <= size * COPIED_LINE_MAXIMUM_THICKNESS_RATIO
        and abs(_center_y(span) - _center_y(previous)) <= size / 2
        and second.x >= _right(previous) - size / 2
    )


def _is_next_line(previous: TextMetadata, span: TextMetadata, size: float) -> bool:
    first, second = previous.bounding_box, span.bounding_box
    return (
        max(first.height, second.height) <= size * COPIED_LINE_MAXIMUM_THICKNESS_RATIO
        and min(_font_size(previous), _font_size(span))
        >= size * COPIED_LINE_MINIMUM_SIZE_RATIO
        and 0 < _center_y(span) - _center_y(previous)
        <= size * COPIED_LINE_MAXIMUM_PITCH_RATIO
        and first.x < _right(span)
        and second.x < _right(previous)
    )


def _is_next_column(previous: TextMetadata, span: TextMetadata, size: float) -> bool:
    """Return whether vertical text goes on in the column to the left."""
    first, second = previous.bounding_box, span.bounding_box
    return (
        has_wide_characters(previous.text)
        and has_wide_characters(span.text)
        and max(first.width, second.width) <= size * COPIED_LINE_MAXIMUM_THICKNESS_RATIO
        and 0 < first.x - second.x <= size * COPIED_LINE_MAXIMUM_PITCH_RATIO
        and second.y < first.y + first.height - size / 2
    )


def _right(span: TextMetadata) -> float:
    return span.bounding_box.x + span.bounding_box.width


def _center_y(span: TextMetadata) -> float:
    return span.bounding_box.y + span.bounding_box.height / 2


def _font_size(span: TextMetadata) -> float:
    return float(span.font_size.removesuffix("px"))
