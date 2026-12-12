import logging
from collections.abc import Iterable
from dataclasses import replace

from ...ocr2pdf.model.metadata import BoundingBox, PageMetadata
from ..model.constant import (
    STRAY_PLACEMENT_MARGIN_RATIO,
    STRAY_PLACEMENT_MINIMUM_MARGIN,
)
from ..model.layout_placement import LayoutPlacement

logger = logging.getLogger(__name__)


def anchor_stray_placements(
    placements: list[LayoutPlacement], ocr: PageMetadata
) -> list[LayoutPlacement]:
    """Move placements the layout model put away from their own text back onto it.

    A placement that neither covers nor nears its spans' OCR boxes would erase
    and letter another part of the page, so it takes the OCR boxes instead.
    """
    anchored = []
    for placement in placements:
        source = _union(
            ocr.text[span_id].bounding_box for span_id in placement.span_ids
        )
        margin = max(
            STRAY_PLACEMENT_MINIMUM_MARGIN,
            STRAY_PLACEMENT_MARGIN_RATIO * max(source.width, source.height),
        )
        near = _grow(source, margin)
        if _intersects(placement.bounding_box, near) or any(
            _intersects(region, near) for region in placement.erase_regions
        ):
            anchored.append(placement)
            continue
        logger.warning(
            "Layout placement moved to its OCR text page: %s span_ids: %s",
            ocr.page,
            placement.span_ids,
        )
        anchored.append(
            replace(placement, bounding_box=source, erase_regions=(source,))
        )
    return anchored


def _union(boxes: Iterable[BoundingBox]) -> BoundingBox:
    items = list(boxes)
    x0 = min(box.x for box in items)
    y0 = min(box.y for box in items)
    x1 = max(box.x + box.width for box in items)
    y1 = max(box.y + box.height for box in items)
    return BoundingBox(x0, y0, x1 - x0, y1 - y0)


def _grow(box: BoundingBox, margin: float) -> BoundingBox:
    return BoundingBox(
        box.x - margin, box.y - margin, box.width + 2 * margin, box.height + 2 * margin
    )


def _intersects(first: BoundingBox, second: BoundingBox) -> bool:
    return (
        first.x < second.x + second.width
        and second.x < first.x + first.width
        and first.y < second.y + second.height
        and second.y < first.y + first.height
    )
