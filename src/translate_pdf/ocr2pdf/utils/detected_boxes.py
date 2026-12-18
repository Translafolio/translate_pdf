"""Replace estimated text boxes with the lines measured on the page."""

import unicodedata
from dataclasses import replace
from statistics import median

import pymupdf

from ..model.constant import (
    DETECTED_ADJACENT_LINE_GAP_RATIO,
    DETECTED_ADJACENT_LINE_MINIMUM_OVERLAP,
    DETECTED_LETTERING_MINIMUM_RATIO,
    DETECTED_LINE_MINIMUM_OVERLAP,
    DETECTED_SKIPPED_LINE_MARGIN_RATIO,
    DETECTED_TEXT_MINIMUM_COVERAGE,
    VERTICAL_LINE_MINIMUM_ASPECT,
)
from ..model.metadata import BoundingBox, TextMetadata, TextSpan


def snap_to_detected_lines(
    spans: list[TextMetadata], lines: list[TextSpan]
) -> list[TextMetadata]:
    """Fit each span's box and lettering size to the lines measured inside it.

    Text is never changed. A span keeps its box when too little of its text was
    found there. Model boxes are often narrower than the lettering, so a line
    found just outside one joins it when the line's text is part of its reading.
    """
    assigned: list[list[TextSpan]] = [[] for _ in spans]
    unowned: list[TextSpan] = []
    for line in lines:
        index = _owning_span(pymupdf.Rect(line["bbox"]), spans)
        if index is None:
            unowned.append(line)
        else:
            assigned[index].append(line)
    _join_adjacent_lines(spans, assigned, unowned)
    return [_snap(span, found) for span, found in zip(spans, assigned, strict=True)]


def _join_adjacent_lines(
    spans: list[TextMetadata],
    assigned: list[list[TextSpan]],
    unowned: list[TextSpan],
) -> None:
    """Move unowned lines beside a span, and read in it, into that span.

    Repeats until nothing moves, so the columns of a bubble join one by one.
    """
    readings = [_compact(span.text) for span in spans]
    remaining = [line for line in unowned if _is_joinable(line)]
    moved = True
    while moved and remaining:
        moved = False
        for line in list(remaining):
            text = _compact(line["text"])
            candidates = [
                index
                for index, found in enumerate(assigned)
                if found
                and text in readings[index]
                and not _is_ruby(line, found)
                and _is_adjacent(pymupdf.Rect(line["bbox"]), found, line["size"])
            ]
            # A line that could belong to several regions is left alone.
            if len(candidates) == 1:
                assigned[candidates[0]].append(line)
                remaining.remove(line)
                moved = True


def _is_joinable(line: TextSpan) -> bool:
    return any(character.isalnum() for character in _compact(line["text"]))


def _is_ruby(line: TextSpan, found: list[TextSpan]) -> bool:
    thickest = max(item["size"] for item in found)
    return line["size"] < thickest * DETECTED_LETTERING_MINIMUM_RATIO


def _is_adjacent(line: pymupdf.Rect, found: list[TextSpan], size: float) -> bool:
    """Return whether ``line`` continues the lines already found for a span.

    Columns sit side by side and rows one above another, so the line must be
    close along one axis and share most of its length along the other.
    """
    reach = size * DETECTED_ADJACENT_LINE_GAP_RATIO
    for other in (pymupdf.Rect(item["bbox"]) for item in found):
        horizontal_gap = max(other.x0 - line.x1, line.x0 - other.x1)
        vertical_gap = max(other.y0 - line.y1, line.y0 - other.y1)
        shared_height = min(line.y1, other.y1) - max(line.y0, other.y0)
        shared_width = min(line.x1, other.x1) - max(line.x0, other.x0)
        if horizontal_gap <= reach and shared_height >= (
            line.height * DETECTED_ADJACENT_LINE_MINIMUM_OVERLAP
        ):
            return True
        if vertical_gap <= reach and shared_width >= (
            line.width * DETECTED_ADJACENT_LINE_MINIMUM_OVERLAP
        ):
            return True
    return False


def _compact(text: str) -> str:
    return "".join(unicodedata.normalize("NFKC", text).split())


def _owning_span(line: pymupdf.Rect, spans: list[TextMetadata]) -> int | None:
    """Return the span holding most of a line, preferring the smallest box."""
    candidates: list[tuple[float, float, int]] = []
    for index, span in enumerate(spans):
        region = _rect(span.bounding_box)
        if line.is_empty or not region.intersects(line):
            continue
        share = (region & line).get_area() / line.get_area()
        if share >= DETECTED_LINE_MINIMUM_OVERLAP:
            candidates.append((share, -region.get_area(), index))
    return max(candidates)[2] if candidates else None


def _snap(span: TextMetadata, lines: list[TextSpan]) -> TextMetadata:
    found = sum(_character_count(line["text"]) for line in lines)
    if not lines or found < _character_count(span.text) * DETECTED_TEXT_MINIMUM_COVERAGE:
        return span
    bounds = pymupdf.Rect(lines[0]["bbox"])
    for line in lines[1:]:
        bounds |= pymupdf.Rect(line["bbox"])
    thickest = max(line["size"] for line in lines)
    size = median(
        line["size"]
        for line in lines
        if line["size"] >= thickest * DETECTED_LETTERING_MINIMUM_RATIO
    )
    if _has_punctuation_line(span.text) or _has_unmeasured_line(span.text, lines):
        bounds = _cover_skipped_line(
            bounds, _rect(span.bounding_box), size, vertical=_reads_vertically(lines)
        )
    return replace(
        span,
        font_size=f"{size:.3g}px",
        bounding_box=BoundingBox(bounds.x0, bounds.y0, bounds.width, bounds.height),
    )


def _reads_vertically(lines: list[TextSpan]) -> bool:
    """Return whether the measured lines are columns.

    The shape of the whole block does not tell: many short columns side by side
    are wider than tall. A lone character is about square, so only longer lines
    vote, and the block's shape decides when none do or the votes are even.
    """
    columns = rows = 0
    bounds = pymupdf.Rect(lines[0]["bbox"])
    for line in lines:
        box = pymupdf.Rect(line["bbox"])
        bounds |= box
        characters = _character_count(line["text"])
        if box.height >= box.width * VERTICAL_LINE_MINIMUM_ASPECT:
            columns += characters
        elif box.width >= box.height * VERTICAL_LINE_MINIMUM_ASPECT:
            rows += characters
    if columns == rows:
        return bounds.height > bounds.width
    return columns > rows


def _cover_skipped_line(
    measured: pymupdf.Rect, estimate: pymupdf.Rect, size: float, *, vertical: bool
) -> pymupdf.Rect:
    """Extend toward the model box, beside columns or below horizontal lines.

    Detectors skip a line of only "!!!" or "…", and sometimes a whole column
    such as "こと!!!". The other axis stays measured, so the box does not reach
    into a neighboring region.
    """
    reach = size * DETECTED_SKIPPED_LINE_MARGIN_RATIO
    if vertical:
        return pymupdf.Rect(
            min(measured.x0, estimate.x0 - reach),
            measured.y0,
            max(measured.x1, estimate.x1 + reach),
            measured.y1,
        )
    return pymupdf.Rect(
        measured.x0,
        min(measured.y0, estimate.y0 - reach),
        measured.x1,
        max(measured.y1, estimate.y1 + reach),
    )


def _has_unmeasured_line(text: str, lines: list[TextSpan]) -> bool:
    """Return whether a line of the reading matches none of the measured lines."""
    measured = [_compact(line["text"]) for line in lines]
    return any(
        reading
        and not any(found and (found in reading or reading in found) for found in measured)
        for reading in (_compact(line) for line in text.splitlines())
    )


def _has_punctuation_line(text: str) -> bool:
    return any(
        line.strip() and not any(character.isalnum() for character in line)
        for line in text.splitlines()
    )


def _character_count(text: str) -> int:
    return len("".join(text.split()))


def _rect(box: BoundingBox) -> pymupdf.Rect:
    return pymupdf.Rect(box.x, box.y, box.x + box.width, box.y + box.height)
