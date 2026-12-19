"""Replace estimated text boxes with the lines measured on the page."""

from dataclasses import replace
from statistics import median

import pymupdf

from ..model.constant import (
    DETECTED_ADJACENT_LINE_GAP_RATIO,
    DETECTED_ADJACENT_LINE_MINIMUM_OVERLAP,
    DETECTED_LETTERING_MINIMUM_RATIO,
    DETECTED_LINE_MINIMUM_OVERLAP,
    DETECTED_READ_LINE_MINIMUM_SHARE,
    DETECTED_REPEAT_MINIMUM_LETTERS,
    DETECTED_REPEAT_MINIMUM_SHARE,
    DETECTED_SHOUT_MAXIMUM_RATIO,
    DETECTED_SKIPPED_LINE_MARGIN_RATIO,
    DETECTED_SKIPPED_LINE_MAXIMUM_RATIO,
    DETECTED_TEXT_MINIMUM_COVERAGE,
    SPEECH_REGION_KINDS,
    VERTICAL_LINE_MINIMUM_ASPECT,
)
from ..model.metadata import BoundingBox, TextMetadata, TextSpan
from .text_similarity import compact_text, letter_count, repeated_share


def snap_to_detected_lines(
    spans: list[TextMetadata], lines: list[TextSpan]
) -> list[TextMetadata]:
    """Fit each span's box and lettering size to the lines measured inside it.

    Text is never changed. A span keeps its box when too little of its text was
    found there. Model boxes are often narrower than the lettering, so a line
    found just outside one joins it when the line's text is part of its reading.
    """
    assigned, _ = assign_lines(spans, lines)
    return [_snap(span, found) for span, found in zip(spans, assigned, strict=True)]


def assign_lines(
    spans: list[TextMetadata], lines: list[TextSpan]
) -> tuple[list[list[TextSpan]], list[TextSpan]]:
    """Return the measured lines of each span, and those that belong to none."""
    assigned: list[list[TextSpan]] = [[] for _ in spans]
    unowned: list[TextSpan] = []
    for line in lines:
        index = _owning_span(pymupdf.Rect(line["bbox"]), spans)
        if index is None:
            unowned.append(line)
        else:
            assigned[index].append(line)
    remaining = _join_adjacent_lines(spans, assigned, unowned)
    return assigned, remaining


def drop_misplaced_repeats(
    spans: list[TextMetadata], lines: list[TextSpan]
) -> list[TextMetadata]:
    """Leave out speech that repeats another region where no text was measured.

    Vision models sometimes state a text twice, the second time at a wrong place.
    """
    assigned, _ = assign_lines(spans, lines)
    return [
        span
        for span, found in zip(spans, assigned, strict=True)
        if found
        or span.kind not in SPEECH_REGION_KINDS
        or letter_count(span.text) < DETECTED_REPEAT_MINIMUM_LETTERS
        or not any(
            other is not span
            and other_found
            and repeated_share(span.text, other.text) >= DETECTED_REPEAT_MINIMUM_SHARE
            for other, other_found in zip(spans, assigned, strict=True)
        )
    ]


def _join_adjacent_lines(
    spans: list[TextMetadata],
    assigned: list[list[TextSpan]],
    unowned: list[TextSpan],
) -> list[TextSpan]:
    """Move unowned lines beside a span, and read in it, into that span.

    Repeats until nothing moves, so the columns of a bubble join one by one.
    Return the lines that are left.
    """
    readings = [compact_text(span.text) for span in spans]
    remaining = [line for line in unowned if letter_count(line["text"])]
    moved = True
    while moved and remaining:
        moved = False
        for line in list(remaining):
            text = compact_text(line["text"])
            candidates = [
                index
                for index, found in enumerate(assigned)
                if found
                and text in readings[index]
                and not is_ruby(line, found)
                and is_adjacent(pymupdf.Rect(line["bbox"]), found, line["size"])
            ]
            # A line that could belong to several regions is left alone.
            if len(candidates) == 1:
                assigned[candidates[0]].append(line)
                remaining.remove(line)
                moved = True
    return remaining


def is_ruby(line: TextSpan, found: list[TextSpan]) -> bool:
    """Return whether a line is much smaller than the lettering beside it."""
    thickest = max(item["size"] for item in found)
    return line["size"] < thickest * DETECTED_LETTERING_MINIMUM_RATIO


def is_adjacent(line: pymupdf.Rect, found: list[TextSpan], size: float) -> bool:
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
    size = _lettering_size(span.text, lines)
    before, after = _unmeasured_ends(span.text, lines)
    if before or after:
        bounds = _cover_skipped_lines(
            bounds,
            _rect(span.bounding_box),
            size,
            before,
            after,
            vertical=reads_vertically(lines),
        )
    return replace(
        span,
        font_size=f"{size:.3g}px",
        bounding_box=BoundingBox(bounds.x0, bounds.y0, bounds.width, bounds.height),
    )


def reads_vertically(lines: list[TextSpan]) -> bool:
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


def _lettering_size(reading: str, lines: list[TextSpan]) -> float:
    """Return the size most characters of a reading are printed at.

    A shout at the start of a text does not set the size of the rest, and ruby,
    which is not part of the reading, does not count.
    """
    thickest = max(line["size"] for line in lines)
    read = [
        line
        for line in lines
        if repeated_share(line["text"], reading) >= DETECTED_READ_LINE_MINIMUM_SHARE
        and line["size"] >= thickest * DETECTED_SHOUT_MAXIMUM_RATIO
    ]
    if not read:
        return median(
            line["size"]
            for line in lines
            if line["size"] >= thickest * DETECTED_LETTERING_MINIMUM_RATIO
        )
    return median(
        line["size"] for line in read for _ in range(max(1, letter_count(line["text"])))
    )


def _cover_skipped_lines(
    measured: pymupdf.Rect,
    estimate: pymupdf.Rect,
    size: float,
    before: int,
    after: int,
    *,
    vertical: bool,
) -> pymupdf.Rect:
    """Extend to the lines that were read first or last but not measured.

    Detectors skip a line of only "!!!" or "…", and sometimes a whole column
    such as "こと!!!". The box grows by the size of those lines, or up to the
    model box when that is a little farther. Columns follow each other from right
    to left and rows from top to bottom. The other axis stays measured, so the
    box does not reach into a neighboring region.
    """
    reach = size * DETECTED_SKIPPED_LINE_MARGIN_RATIO

    def grown(lines: int, distance: float) -> float:
        if not lines:
            return 0.0
        room = lines * size * DETECTED_SKIPPED_LINE_MAXIMUM_RATIO
        return min(room, max(lines * size, distance + reach))

    if vertical:
        return pymupdf.Rect(
            measured.x0 - grown(after, measured.x0 - estimate.x0),
            measured.y0,
            measured.x1 + grown(before, estimate.x1 - measured.x1),
            measured.y1,
        )
    return pymupdf.Rect(
        measured.x0,
        measured.y0 - grown(before, measured.y0 - estimate.y0),
        measured.x1,
        measured.y1 + grown(after, estimate.y1 - measured.y1),
    )


def _unmeasured_ends(reading: str, lines: list[TextSpan]) -> tuple[int, int]:
    """Return how many lines at the start and end of a reading were not measured."""
    found = [line["text"] for line in lines]
    measured = [
        any(
            max(repeated_share(line, text), repeated_share(text, line))
            >= DETECTED_READ_LINE_MINIMUM_SHARE
            for text in found
        )
        for line in reading.splitlines()
        if compact_text(line)
    ]
    if not any(measured):
        return 0, 0
    return measured.index(True), measured[::-1].index(True)


def _character_count(text: str) -> int:
    return len("".join(text.split()))


def _rect(box: BoundingBox) -> pymupdf.Rect:
    return pymupdf.Rect(box.x, box.y, box.x + box.width, box.y + box.height)
