"""Replace estimated text boxes with the lines measured on the page."""

from dataclasses import replace
from statistics import median

import pymupdf

from ..model.constant import (
    DETECTED_LETTERING_MINIMUM_RATIO,
    DETECTED_LINE_MINIMUM_OVERLAP,
    DETECTED_SKIPPED_LINE_MARGIN_RATIO,
    DETECTED_TEXT_MINIMUM_COVERAGE,
)
from ..model.metadata import BoundingBox, TextMetadata, TextSpan


def snap_to_detected_lines(
    spans: list[TextMetadata], lines: list[TextSpan]
) -> list[TextMetadata]:
    """Fit each span's box and lettering size to the lines measured inside it.

    Text is never changed. A span keeps its box when too little of its text was
    found there.
    """
    assigned: list[list[TextSpan]] = [[] for _ in spans]
    for line in lines:
        index = _owning_span(pymupdf.Rect(line["bbox"]), spans)
        if index is not None:
            assigned[index].append(line)
    return [_snap(span, found) for span, found in zip(spans, assigned, strict=True)]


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
    if _has_punctuation_line(span.text):
        bounds = _cover_skipped_line(bounds, _rect(span.bounding_box), size)
    return replace(
        span,
        font_size=f"{size:.3g}px",
        bounding_box=BoundingBox(bounds.x0, bounds.y0, bounds.width, bounds.height),
    )


def _cover_skipped_line(
    measured: pymupdf.Rect, estimate: pymupdf.Rect, size: float
) -> pymupdf.Rect:
    """Extend toward the model box, beside columns or below horizontal lines.

    Detectors skip a line of only "!!!" or "…". The other axis stays measured, so
    the box does not reach into a neighboring region.
    """
    reach = size * DETECTED_SKIPPED_LINE_MARGIN_RATIO
    if measured.height > measured.width:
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


def _has_punctuation_line(text: str) -> bool:
    return any(
        line.strip() and not any(character.isalnum() for character in line)
        for line in text.splitlines()
    )


def _character_count(text: str) -> int:
    return len("".join(text.split()))


def _rect(box: BoundingBox) -> pymupdf.Rect:
    return pymupdf.Rect(box.x, box.y, box.x + box.width, box.y + box.height)
