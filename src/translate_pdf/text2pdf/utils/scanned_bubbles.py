from collections import Counter
from dataclasses import dataclass, replace
from math import isfinite, sqrt
from typing import cast

import cv2
import numpy as np
import pymupdf
from numpy.typing import NDArray

from ...ocr2pdf.model.metadata import BoundingBox, PageMetadata
from ..model.constant import (
    BUBBLE_ERASE_MARGIN,
    BUBBLE_LIGHT_THRESHOLD,
    BUBBLE_MAX_PAGE_FRACTION,
    BUBBLE_MAX_PIXELS,
    BUBBLE_MAXIMUM_PIECES_PER_CHARACTER,
    BUBBLE_MINIMUM_FILL,
    BUBBLE_MINIMUM_PIECE_PIXELS,
    BUBBLE_MINIMUM_PIECES_PER_CHARACTER,
    BUBBLE_MINIMUM_SEED_FRACTION,
    BUBBLE_MINIMUM_SHARE,
    BUBBLE_MINIMUM_SIZE_IN_FONTS,
    BUBBLE_MINIMUM_TEXT_AREA_RATIO,
    BUBBLE_PIXELS_PER_POINT,
    BUBBLE_TEXT_INSET,
)
from ..model.layout_placement import LayoutPlacement


@dataclass(frozen=True)
class _Bubble:
    label: int
    bounds: pymupdf.IRect
    text: pymupdf.IRect


@dataclass(frozen=True)
class _LightRegions:
    labels: NDArray[np.int32]
    stats: NDArray[np.int32]
    scale: float


def snap_scanned_bubbles(
    page: pymupdf.Page, placements: list[LayoutPlacement], ocr: PageMetadata
) -> tuple[list[LayoutPlacement], PageMetadata]:
    """Move drifted boxes onto the speech bubble or caption box they point at.

    A bubble is an enclosed light region whose holes are the lettering. It is
    accepted only when the amount of lettering inside matches the OCR text.
    Placements without such a bubble, such as text on artwork, are unchanged.
    """
    regions = _light_regions(page)
    found = {
        index: bubble
        for index, placement in enumerate(placements)
        if (bubble := _matching_bubble(regions, placement, ocr)) is not None
    }
    # Two placements claiming one bubble means the match is ambiguous.
    claims = Counter(bubble.label for bubble in found.values())
    snapped = placements.copy()
    spans = ocr.text.copy()
    for index, bubble in found.items():
        if claims[bubble.label] > 1:
            continue
        text = _points(bubble.text, regions.scale)
        snapped[index] = replace(
            placements[index],
            bounding_box=_text_box(
                bubble, placements[index].bounding_box, regions.scale
            ),
            erase_regions=(
                _bounds(
                    text
                    + (
                        -BUBBLE_ERASE_MARGIN,
                        -BUBBLE_ERASE_MARGIN,
                        BUBBLE_ERASE_MARGIN,
                        BUBBLE_ERASE_MARGIN,
                    )
                ),
            ),
        )
        for span_id in placements[index].span_ids:
            spans[span_id] = replace(spans[span_id], bounding_box=_bounds(text))
    return snapped, replace(ocr, text=spans)


def _light_regions(page: pymupdf.Page) -> _LightRegions:
    scale = min(BUBBLE_PIXELS_PER_POINT, sqrt(BUBBLE_MAX_PIXELS / page.rect.get_area()))
    pixmap = page.get_pixmap(
        matrix=pymupdf.Matrix(scale, scale),
        colorspace=pymupdf.csGRAY,
        alpha=False,
        annots=False,
    )
    gray = np.frombuffer(pixmap.samples_mv, dtype=np.uint8).reshape(
        pixmap.height, pixmap.width
    )
    light = (gray >= BUBBLE_LIGHT_THRESHOLD).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        light, connectivity=4, ltype=cv2.CV_32S
    )
    # CV_32S is int32; OpenCV's stubs allow floating-point labels too.
    return _LightRegions(
        cast(NDArray[np.int32], labels), np.asarray(stats, dtype=np.int32), scale
    )


def _matching_bubble(
    regions: _LightRegions, placement: LayoutPlacement, ocr: PageMetadata
) -> _Bubble | None:
    height, width = regions.labels.shape
    seed = pymupdf.Rect()
    for box in (
        placement.bounding_box,
        *placement.erase_regions,
        *(ocr.text[span_id].bounding_box for span_id in placement.span_ids),
    ):
        seed |= _rect(box) * regions.scale
    area = seed.irect & pymupdf.IRect(0, 0, width, height)
    if area.is_empty:
        return None
    characters = sum(
        len("".join(ocr.text[span_id].text.split())) for span_id in placement.span_ids
    )
    font_size = max(
        (_font_size(ocr.text[span_id].font_size) for span_id in placement.span_ids),
        default=0.0,
    )
    minimum_side = BUBBLE_MINIMUM_SIZE_IN_FONTS * font_size * regions.scale
    overlap = np.bincount(
        regions.labels[area.y0 : area.y1, area.x0 : area.x1].ravel()
    ).astype(np.float64)
    sizes = regions.stats[: len(overlap), cv2.CC_STAT_AREA].astype(np.float64)
    # A bubble lies mostly inside the model's box; a panel background mostly
    # outside it, however many pixels the two share.
    share = overlap / np.maximum(sizes, 1.0)
    eligible = (sizes >= BUBBLE_MINIMUM_SEED_FRACTION * area.get_area()) & (
        share >= BUBBLE_MINIMUM_SHARE
    )
    eligible[0] = False  # Label 0 is the ink, not a light region.
    for label in np.flatnonzero(eligible)[np.argsort(-share[eligible])]:
        bubble = _bubble(regions, int(label), characters)
        if bubble is not None and min(bubble.bounds.width, bubble.bounds.height) >= (
            minimum_side
        ):
            return bubble
    return None


def _bubble(regions: _LightRegions, label: int, characters: int) -> _Bubble | None:
    height, width = regions.labels.shape
    x, y, w, h = (int(value) for value in regions.stats[label][:4])
    if (
        x == 0
        or y == 0
        or x + w >= width
        or y + h >= height
        or w * h > BUBBLE_MAX_PAGE_FRACTION * width * height
    ):
        return None
    region = (regions.labels[y : y + h, x : x + w] == label).astype(np.uint8)
    contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(region)
    cv2.drawContours(filled, contours, -1, 1, cv2.FILLED)
    holes = ((filled > 0) & (region == 0)).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(
        holes, connectivity=8, ltype=cv2.CV_32S
    )
    pieces = [
        stats[piece]
        for piece in range(1, count)
        if int(stats[piece][cv2.CC_STAT_AREA]) >= BUBBLE_MINIMUM_PIECE_PIXELS
    ]
    if not (
        BUBBLE_MINIMUM_PIECES_PER_CHARACTER * characters
        <= len(pieces)
        <= max(1.0, BUBBLE_MAXIMUM_PIECES_PER_CHARACTER * characters)
    ):
        return None
    text = pymupdf.IRect()
    for px, py, pw, ph, _ in pieces:
        text |= pymupdf.IRect(
            x + int(px), y + int(py), x + int(px + pw), y + int(py + ph)
        )
    light_share = int(regions.stats[label][cv2.CC_STAT_AREA]) / (w * h)
    if (
        light_share < BUBBLE_MINIMUM_FILL
        or w * h < BUBBLE_MINIMUM_TEXT_AREA_RATIO * text.get_area()
    ):
        return None
    return _Bubble(label, pymupdf.IRect(x, y, x + w, y + h), text)


def _text_box(bubble: _Bubble, planned: BoundingBox, scale: float) -> BoundingBox:
    # The largest rectangle inside an oval keeps about 70% of each side. Keep
    # the part of the planned box inside the bubble so snapping never shrinks it.
    bounds = _points(bubble.bounds, scale)
    dx, dy = bounds.width * BUBBLE_TEXT_INSET, bounds.height * BUBBLE_TEXT_INSET
    inner = pymupdf.Rect(bounds.x0 + dx, bounds.y0 + dy, bounds.x1 - dx, bounds.y1 - dy)
    kept = _rect(planned) & bounds
    area = inner | _points(bubble.text, scale)
    if not kept.is_empty:
        area |= kept
    return _bounds(area & bounds)


def _font_size(value: str) -> float:
    number = value.strip().removesuffix("px").removesuffix("pt").strip()
    try:
        size = float(number)
    except ValueError:
        return 0.0
    return size if isfinite(size) and size > 0 else 0.0


def _points(rect: pymupdf.IRect, scale: float) -> pymupdf.Rect:
    return pymupdf.Rect(rect) / scale


def _rect(box: BoundingBox) -> pymupdf.Rect:
    return pymupdf.Rect(box.x, box.y, box.x + box.width, box.y + box.height)


def _bounds(rect: pymupdf.Rect) -> BoundingBox:
    return BoundingBox(rect.x0, rect.y0, rect.width, rect.height)
