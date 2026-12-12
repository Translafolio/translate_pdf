from collections.abc import Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from itertools import pairwise

from ..model.constant import (
    LLM_OCR_BAND_COUNT,
    LLM_OCR_BAND_DUPLICATE_OVERLAP,
    LLM_OCR_BAND_DUPLICATE_TEXT_SIMILARITY,
    LLM_OCR_BAND_EDGE_TOLERANCE,
    LLM_OCR_BAND_MINIMUM_ASPECT,
    LLM_OCR_BAND_OVERLAP,
)
from ..model.metadata import BoundingBox, TextMetadata


@dataclass(frozen=True)
class _Candidate:
    band: int
    span: TextMetadata
    cut: bool
    # Distance from the span's centre to the nearest cut edge of its band.
    clearance: float


def page_bands(page: BoundingBox) -> tuple[BoundingBox, ...]:
    """Split a long page into overlapping bands along its longer side."""
    vertical = page.height >= page.width
    long_side, short_side = (
        (page.height, page.width) if vertical else (page.width, page.height)
    )
    if long_side < LLM_OCR_BAND_MINIMUM_ASPECT * short_side:
        return (page,)
    overlap = LLM_OCR_BAND_OVERLAP * long_side
    length = (long_side + (LLM_OCR_BAND_COUNT - 1) * overlap) / LLM_OCR_BAND_COUNT
    bands = []
    for index in range(LLM_OCR_BAND_COUNT):
        start = index * (length - overlap)
        if vertical:
            bands.append(BoundingBox(page.x, page.y + start, page.width, length))
        else:
            bands.append(BoundingBox(page.x + start, page.y, length, page.height))
    return tuple(bands)


def merge_band_spans(
    page: BoundingBox,
    bands: Sequence[BoundingBox],
    band_spans: Sequence[Sequence[TextMetadata]],
) -> list[TextMetadata]:
    """Combine each band's spans into one page, keeping one copy of shared text.

    Text inside an overlap is read by two bands. Of two copies, a whole one
    beats one cut by a band's edge, and otherwise the copy farther from its
    band's cut edge wins, since boxes drift most near an image's edges.
    """
    if len(bands) == 1:
        return list(band_spans[0])
    vertical = bands[0].width == page.width
    # Matching text counts as one span only near an overlap, where both bands
    # see it; elsewhere repeated words are separate lettering.
    shared = [
        (_start(after, vertical), _end(before, vertical))
        for before, after in pairwise(bands)
    ]
    candidates = [
        _candidate(index, span, band, page, vertical)
        for index, (band, spans) in enumerate(zip(bands, band_spans, strict=True))
        for span in spans
    ]
    return [
        candidate.span
        for candidate in candidates
        if all(
            _beats(candidate, other)
            for other in candidates
            if other.band != candidate.band
            and _same_span(candidate.span, other.span, shared, vertical)
        )
    ]


def _candidate(
    index: int,
    span: TextMetadata,
    band: BoundingBox,
    page: BoundingBox,
    vertical: bool,
) -> _Candidate:
    box = span.bounding_box
    tolerance = LLM_OCR_BAND_EDGE_TOLERANCE * (band.height if vertical else band.width)
    band_start, band_end = _start(band, vertical), _end(band, vertical)
    # Only a cut through the page counts; the page's own edges cut nothing.
    cut_at_start = band_start > _start(page, vertical) + tolerance
    cut_at_end = band_end < _end(page, vertical) - tolerance
    cut = (cut_at_start and _start(box, vertical) <= band_start + tolerance) or (
        cut_at_end and _end(box, vertical) >= band_end - tolerance
    )
    centre = _centre(box, vertical)
    clearance = min(
        centre - band_start if cut_at_start else float("inf"),
        band_end - centre if cut_at_end else float("inf"),
    )
    return _Candidate(index, span, cut, clearance)


def _beats(candidate: _Candidate, other: _Candidate) -> bool:
    if candidate.cut != other.cut:
        return other.cut
    if candidate.cut:
        # Text longer than the overlap is cut in every band: keep the largest piece.
        first, second = (
            _area(candidate.span.bounding_box),
            _area(other.span.bounding_box),
        )
        if first != second:
            return first > second
    elif candidate.clearance != other.clearance:
        return candidate.clearance > other.clearance
    return candidate.band < other.band


def _same_span(
    first: TextMetadata,
    second: TextMetadata,
    shared: Sequence[tuple[float, float]],
    vertical: bool,
) -> bool:
    if _boxes_overlap(first.bounding_box, second.bounding_box):
        return True
    centres = (
        _centre(first.bounding_box, vertical),
        _centre(second.bounding_box, vertical),
    )
    near_overlap = any(
        all(
            start - (end - start) / 2 <= centre <= end + (end - start) / 2
            for centre in centres
        )
        for start, end in shared
    )
    return near_overlap and _similar_text(first.text, second.text)


def _similar_text(first: str, second: str) -> bool:
    left, right = "".join(first.split()), "".join(second.split())
    return bool(left and right) and (
        SequenceMatcher(None, left, right).ratio()
        >= LLM_OCR_BAND_DUPLICATE_TEXT_SIMILARITY
    )


def _boxes_overlap(first: BoundingBox, second: BoundingBox) -> bool:
    width = min(first.x + first.width, second.x + second.width) - max(first.x, second.x)
    height = min(first.y + first.height, second.y + second.height) - max(
        first.y, second.y
    )
    if width <= 0 or height <= 0:
        return False
    smaller = min(_area(first), _area(second))
    return width * height >= LLM_OCR_BAND_DUPLICATE_OVERLAP * smaller


def _area(box: BoundingBox) -> float:
    return box.width * box.height


def _start(box: BoundingBox, vertical: bool) -> float:
    return box.y if vertical else box.x


def _end(box: BoundingBox, vertical: bool) -> float:
    return box.y + box.height if vertical else box.x + box.width


def _centre(box: BoundingBox, vertical: bool) -> float:
    return (_start(box, vertical) + _end(box, vertical)) / 2
