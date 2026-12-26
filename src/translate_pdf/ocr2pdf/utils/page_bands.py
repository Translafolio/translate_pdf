from collections.abc import Sequence
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from itertools import pairwise

from ..model.constant import (
    LLM_OCR_BAND_COUNT,
    LLM_OCR_BAND_DUPLICATE_OVERLAP,
    LLM_OCR_BAND_DUPLICATE_TEXT_SIMILARITY,
    LLM_OCR_BAND_EDGE_TOLERANCE,
    LLM_OCR_BAND_MATCHING_OVERLAP,
    LLM_OCR_BAND_MINIMUM_ASPECT,
    LLM_OCR_BAND_OVERLAP,
    LLM_OCR_BAND_REPEATED_TEXT,
)
from ..model.metadata import BoundingBox, TextMetadata
from .text_similarity import letter_count, repeated_share


@dataclass(frozen=True)
class _Candidate:
    band: int
    span: TextMetadata
    cut: bool
    # Distance from the span's centre to the nearest cut edge of its band.
    clearance: float


def page_bands(page: BoundingBox, *, force: bool = False) -> tuple[BoundingBox, ...]:
    """Split a long page into overlapping bands along its longer side."""
    vertical = page.height >= page.width
    long_side, short_side = (
        (page.height, page.width) if vertical else (page.width, page.height)
    )
    if not force and long_side < LLM_OCR_BAND_MINIMUM_ASPECT * short_side:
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
    band's cut edge wins, since boxes drift most near an image's edges. A copy
    is only left out for one that is kept, so no text is lost altogether.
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
    kept: dict[int, TextMetadata] = {}
    ranked = sorted(range(len(candidates)), key=lambda index: _rank(candidates[index]))
    for rank, position in enumerate(ranked):
        candidate = candidates[position]
        better = [
            other
            for other in ranked[:rank]
            if candidates[other].band != candidate.band
        ]
        # A better copy that was left out itself stands for one that is kept.
        if any(
            _same_span(
                candidate.span,
                candidates[other].span,
                shared,
                vertical,
                cut=candidate.cut,
            )
            for other in better
        ):
            continue
        span = candidate.span
        if candidate.cut:
            for other in better:
                if other in kept:
                    span = _without_fragments(span, kept[other])
        kept[position] = span
    return [kept[position] for position in sorted(kept)]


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


def _rank(candidate: _Candidate) -> tuple[bool, float, int]:
    """Return a sort key that puts the better copy of a text first."""
    # Text longer than the overlap is cut in every band: prefer the largest piece.
    quality = _area(candidate.span.bounding_box) if candidate.cut else candidate.clearance
    return candidate.cut, -quality, candidate.band


def _same_span(
    span: TextMetadata,
    kept: TextMetadata,
    shared: Sequence[tuple[float, float]],
    vertical: bool,
    *,
    cut: bool,
) -> bool:
    """Return whether ``span`` is another reading of the text in ``kept``.

    Boxes of neighboring bubbles overlap too, so their texts must also agree,
    unless the boxes are nearly the same.
    """
    first, second = span.bounding_box, kept.bounding_box
    repeated = repeated_share(span.text, kept.text)
    if _boxes_overlap(first, second) and (
        repeated >= LLM_OCR_BAND_REPEATED_TEXT
        or _boxes_match(first, second)
        # Only marks, such as "!!", are left of a text cut at its end.
        or (cut and not letter_count(span.text))
    ):
        return True
    if cut and _shared_area(first, second) > 0 and repeated == 1:
        return True
    centres = (_centre(first, vertical), _centre(second, vertical))
    near_overlap = any(
        all(
            start - (end - start) / 2 <= centre <= end + (end - start) / 2
            for centre in centres
        )
        for start, end in shared
    )
    return near_overlap and _similar_text(span.text, kept.text)


def _without_fragments(span: TextMetadata, kept: TextMetadata) -> TextMetadata:
    """Drop the first or last lines that are pieces of a neighbor read whole.

    A band's edge may cut a neighboring bubble, whose remains are then read as
    part of the next one.
    """
    if _shared_area(span.bounding_box, kept.bounding_box) <= 0:
        return span
    lines = span.text.splitlines()
    while len(lines) > 1 and repeated_share(lines[0], kept.text) == 1:
        lines = lines[1:]
    while len(lines) > 1 and repeated_share(lines[-1], kept.text) == 1:
        lines = lines[:-1]
    return replace(span, text="\n".join(lines))


def _similar_text(first: str, second: str) -> bool:
    left, right = "".join(first.split()), "".join(second.split())
    return bool(left and right) and (
        SequenceMatcher(None, left, right).ratio()
        >= LLM_OCR_BAND_DUPLICATE_TEXT_SIMILARITY
    )


def _boxes_overlap(first: BoundingBox, second: BoundingBox) -> bool:
    shared = _shared_area(first, second)
    smaller = min(_area(first), _area(second))
    return shared > 0 and shared >= LLM_OCR_BAND_DUPLICATE_OVERLAP * smaller


def _boxes_match(first: BoundingBox, second: BoundingBox) -> bool:
    shared = _shared_area(first, second)
    return shared >= LLM_OCR_BAND_MATCHING_OVERLAP * (
        _area(first) + _area(second) - shared
    )


def _shared_area(first: BoundingBox, second: BoundingBox) -> float:
    width = min(first.x + first.width, second.x + second.width) - max(first.x, second.x)
    height = min(first.y + first.height, second.y + second.height) - max(
        first.y, second.y
    )
    return max(0.0, width) * max(0.0, height)


def _area(box: BoundingBox) -> float:
    return box.width * box.height


def _start(box: BoundingBox, vertical: bool) -> float:
    return box.y if vertical else box.x


def _end(box: BoundingBox, vertical: bool) -> float:
    return box.y + box.height if vertical else box.x + box.width


def _centre(box: BoundingBox, vertical: bool) -> float:
    return (_start(box, vertical) + _end(box, vertical)) / 2
