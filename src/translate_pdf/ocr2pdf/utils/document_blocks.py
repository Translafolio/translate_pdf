"""Build the text blocks of a document page from its layout and its text runs."""

import re
from dataclasses import replace
from itertools import pairwise
from statistics import median

from ...shared.document.utils.text_markup import plain_text
from ..model.constant import (
    ALGORITHM_STEP_PATTERN,
    CODE_FONT_PATTERN,
    CODE_MINIMUM_FIXED_WIDTH_SHARE,
    GRID_MINIMUM_ROW_SHARE,
    LINE_SPAN_MAXIMUM_GAP_RATIO,
    LINED_BLOCK_MINIMUM_SHORT_SHARE,
    PARAGRAPH_CLOSING_MARKS,
    PARAGRAPH_FILL_TOLERANCE_RATIO,
    PARAGRAPH_FIRST_LINE_INDENT_RATIO,
    PARAGRAPH_SENTENCE_ENDINGS,
    REFERENCE_ENTRY_PATTERN,
    RUN_IN_HEADING_PATTERN,
    TABLE_CELL_GAP_RATIO,
)
from ..model.layout_box import LayoutBox
from ..model.metadata import TextMetadata, TextSpan
from ..model.text_fragment import TextFragment
from ..model.text_region_kind import TextRegionKind
from .metadata import build_text_metadata
from .paragraphs import has_wide_characters, join_wrapped_text
from .text_rows import build_rows

_CODE_FONT = re.compile(CODE_FONT_PATTERN, re.IGNORECASE)
_REFERENCE_ENTRY = re.compile(REFERENCE_ENTRY_PATTERN, re.DOTALL)
_RUN_IN_HEADING = re.compile(RUN_IN_HEADING_PATTERN)
_ALGORITHM_STEP = re.compile(ALGORITHM_STEP_PATTERN)
_CLOSING_TAG = re.compile(r"</(b|i)>$")
_OPENING_TAG = re.compile(r"^<(b|i)>")
_CELL_KINDS = frozenset({TextRegionKind.TABLE, TextRegionKind.FIGURE})
_PROSE_KINDS = frozenset({TextRegionKind.PARAGRAPH, TextRegionKind.LIST_ITEM})


def build_document_blocks(
    boxes: list[LayoutBox], fragments: list[TextFragment], *, scripts: bool
) -> list[TextMetadata]:
    """Return one entry per paragraph, heading, cell or formula, in reading order.

    ``scripts`` marks small raised or lowered runs as ``<sup>`` and ``<sub>``; it
    needs exact sizes, which only the page's own text has. Rotated text is kept
    with the figures, since it is not set in the reading direction.
    """
    blocks: list[TextMetadata] = []
    assigned: list[list[TextFragment]] = [[] for _ in boxes]
    loose: dict[int, list[TextFragment]] = {}
    for fragment in fragments:
        if not fragment.horizontal:
            continue
        index = _owning_box(fragment, boxes)
        if index is None:
            loose.setdefault(fragment.block, []).append(fragment)
        else:
            assigned[index].append(fragment)
    for box, found in zip(boxes, assigned, strict=True):
        kind = box.kind or TextRegionKind.PARAGRAPH
        blocks.extend(_read_block(kind, found, scripts=scripts))
    for found in loose.values():
        blocks.extend(_read_block(TextRegionKind.PARAGRAPH, found, scripts=scripts))
    blocks.extend(_rotated_text(fragments))
    return blocks


def _owning_box(fragment: TextFragment, boxes: list[LayoutBox]) -> int | None:
    """Return the smallest box around the middle of a run."""
    x0, y0, x1, y1 = fragment.bbox
    x, y = (x0 + x1) / 2, (y0 + y1) / 2
    holding = [
        ((box.bbox[2] - box.bbox[0]) * (box.bbox[3] - box.bbox[1]), index)
        for index, box in enumerate(boxes)
        # Layout boxes hug the letters, so a tail or a root may stick out.
        if box.bbox[0] - fragment.size / 4 <= x <= box.bbox[2] + fragment.size / 4
        and box.bbox[1] - fragment.size / 4 <= y <= box.bbox[3] + fragment.size / 4
    ]
    return min(holding)[1] if holding else None


def _read_block(
    kind: TextRegionKind, fragments: list[TextFragment], *, scripts: bool
) -> list[TextMetadata]:
    visible = [fragment for fragment in fragments if fragment.text.strip()]
    if not visible:
        return []
    if _is_code(kind, visible):
        kind = TextRegionKind.CODE
    rows = build_rows(
        fragments,
        scripts=scripts,
        cell_gap=TABLE_CELL_GAP_RATIO
        if kind in _CELL_KINDS
        else LINE_SPAN_MAXIMUM_GAP_RATIO,
    )
    if kind is TextRegionKind.FORMULA or kind is TextRegionKind.CODE:
        return [_printed_block([cell for row in rows for cell in row], kind)]
    if kind in _CELL_KINDS or _is_grid(rows):
        return [_block([cell], kind) for row in rows for cell in row]
    lines = [_merge_cells(row) for row in rows]
    if kind not in _PROSE_KINDS:
        return [_block(lines, kind)]
    return [_block(paragraph, kind) for paragraph in _split_paragraphs(lines, kind)]


def _is_code(kind: TextRegionKind, fragments: list[TextFragment]) -> bool:
    """Return whether a block of several lines is set in a fixed-width font."""
    if kind not in _PROSE_KINDS or len({round(item.baseline) for item in fragments}) < 2:
        return False
    total = sum(len(item.text) for item in fragments)
    fixed = sum(len(item.text) for item in fragments if _CODE_FONT.search(item.font))
    return fixed >= total * CODE_MINIMUM_FIXED_WIDTH_SHARE


def _is_grid(rows: list[list[TextSpan]]) -> bool:
    divided = sum(
        any(
            right["bbox"][0] - left["bbox"][2]
            > left["size"] * LINE_SPAN_MAXIMUM_GAP_RATIO
            for left, right in pairwise(row)
        )
        for row in rows
    )
    return divided > 0 and divided >= len(rows) * GRID_MINIMUM_ROW_SHARE


def _keeps_lines(lines: list[TextSpan]) -> bool:
    """Return whether most lines stop short, so their breaks are part of the text."""
    if len(lines) < 3:
        return False
    right = max(line["bbox"][2] for line in lines)
    size = median(line["size"] for line in lines)
    short = sum(
        line["bbox"][2] < right - size * PARAGRAPH_FILL_TOLERANCE_RATIO
        for line in lines[:-1]
    )
    return short >= (len(lines) - 1) * LINED_BLOCK_MINIMUM_SHORT_SHARE


def _split_paragraphs(
    lines: list[TextSpan], kind: TextRegionKind
) -> list[list[TextSpan]]:
    """Separate paragraphs that layout analysis returned as one block."""
    left = min(line["bbox"][0] for line in lines)
    right = max(line["bbox"][2] for line in lines)
    keeps_lines = _keeps_lines(lines)
    paragraphs = [[lines[0]]]
    for previous, line in pairwise(lines):
        size = line["size"]
        edge = right - size * PARAGRAPH_FILL_TOLERANCE_RATIO
        stopped_short = previous["bbox"][2] < edge
        indent = left + size * PARAGRAPH_FIRST_LINE_INDENT_RATIO
        # In a list item the first line hangs out, and every other one is indented.
        indented = (
            kind is TextRegionKind.PARAGRAPH
            and line["bbox"][0] > indent >= previous["bbox"][0]
        )
        ends = _ends_sentence(previous["text"])
        if (
            _REFERENCE_ENTRY.match(line["text"])
            or _ALGORITHM_STEP.match(plain_text(line["text"]))
            or (stopped_short and (keeps_lines or ends))
            or (ends and (indented or _RUN_IN_HEADING.match(line["text"])))
        ):
            paragraphs.append([line])
        else:
            paragraphs[-1].append(line)
    return paragraphs


def _ends_sentence(text: str) -> bool:
    ending = plain_text(text).rstrip().rstrip(PARAGRAPH_CLOSING_MARKS)
    return ending.endswith((*PARAGRAPH_SENTENCE_ENDINGS, "。", "！", "？"))


def _merge_cells(row: list[TextSpan]) -> TextSpan:
    return row[0] if len(row) == 1 else _union(row, " ".join(i["text"] for i in row))


def _printed_block(lines: list[TextSpan], kind: TextRegionKind) -> TextMetadata:
    """Return a block that stays as printed, with its lines and without marks."""
    text = "\n".join(plain_text(line["text"]) for line in lines)
    return replace(build_text_metadata(_union(lines, text)), kind=kind)


def _block(lines: list[TextSpan], kind: TextRegionKind) -> TextMetadata:
    text = lines[0]["text"]
    for line in lines[1:]:
        text = _continue_text(text, line["text"])
    if kind in _PROSE_KINDS and _REFERENCE_ENTRY.match(text):
        kind = TextRegionKind.REFERENCE
    return replace(build_text_metadata(_union(lines, text.strip())), kind=kind)


def _continue_text(text: str, line: str) -> str:
    # Words in another style are marked on each line; join the marks of both.
    ending, opening = _CLOSING_TAG.search(text), _OPENING_TAG.match(line)
    if ending and opening and ending[1] == opening[1]:
        return _continue_text(text[: ending.start()], line[opening.end() :])
    # Chinese and Japanese lines continue without a space.
    if has_wide_characters(text[-1:]) and has_wide_characters(line[:1]):
        return text + line
    return join_wrapped_text(text, line)


def _union(lines: list[TextSpan], text: str) -> TextSpan:
    dominant = max(lines, key=lambda line: len(line["text"]))
    return {
        "text": text,
        "font": dominant["font"],
        "size": dominant["size"],
        "bbox": (
            min(line["bbox"][0] for line in lines),
            min(line["bbox"][1] for line in lines),
            max(line["bbox"][2] for line in lines),
            max(line["bbox"][3] for line in lines),
        ),
    }


def _rotated_text(fragments: list[TextFragment]) -> list[TextMetadata]:
    return [
        replace(
            build_text_metadata(
                {
                    "text": fragment.text.strip(),
                    "font": fragment.font,
                    "size": fragment.size,
                    "bbox": fragment.bbox,
                }
            ),
            kind=TextRegionKind.FIGURE,
        )
        for fragment in fragments
        if not fragment.horizontal and fragment.text.strip()
    ]
