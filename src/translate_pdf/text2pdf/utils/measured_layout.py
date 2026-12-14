"""Place translations on OCR boxes that were measured on the page.

A layout model only estimates positions, so it is not asked when the OCR engine
already knows where each text block is.
"""

from dataclasses import replace

import pymupdf

from ...ocr2pdf.model.metadata import BoundingBox, PageMetadata
from ...translate.model.metadata import TranslatedPageMetadata
from ..model.constant import (
    MEASURED_CJK_SIZE_RATIO,
    MEASURED_COLUMN_MINIMUM_ASPECT,
    MEASURED_FONT_STYLE,
)
from ..model.font_asset import FontAsset
from ..model.layout_placement import LayoutPlacement
from ..model.text2pdf_config import Text2PdfConfig
from .box_font_size import uses_non_latin_script
from .ocr_layout_fallback import build_ocr_layout_fallback


def build_measured_layout(
    page: pymupdf.Page,
    ocr_page: PageMetadata,
    translated_page: TranslatedPageMetadata,
    fonts: tuple[FontAsset, ...],
    config: Text2PdfConfig,
) -> list[LayoutPlacement]:
    """Return one placement per OCR box, erasing exactly that box."""
    placements = build_ocr_layout_fallback(
        page, ocr_page, translated_page, fonts, config
    )
    boxes = [span.bounding_box for span in ocr_page.text]
    widened: list[LayoutPlacement] = []
    for placement in placements:
        span_id = placement.span_ids[0]
        text = translated_page.text[span_id].translation.translation
        box = placement.bounding_box
        size = placement.font_size
        if not uses_non_latin_script(text):
            box = _widen_column(box, boxes[:span_id] + boxes[span_id + 1 :], page.rect)
        if uses_non_latin_script(ocr_page.text[span_id].text):
            size *= MEASURED_CJK_SIZE_RATIO
        widened.append(
            replace(
                placement,
                bounding_box=box,
                font_size=size,
                font_index=_font_index(fonts, config, placement.font_index),
                # Comic lettering is heavy, and some fonts load in a thin weight.
                bold=True,
            )
        )
    return widened


def _font_index(
    fonts: tuple[FontAsset, ...], config: Text2PdfConfig, fallback: int
) -> int:
    # A configured family already comes first. Otherwise avoid thin weights.
    if config.font_family is not None:
        return fallback
    return next(
        (i for i, font in enumerate(fonts) if font.style == MEASURED_FONT_STYLE),
        fallback,
    )


def _widen_column(
    box: BoundingBox, others: list[BoundingBox], page: pymupdf.Rect
) -> BoundingBox:
    """Widen a tall box, stopping halfway to the neighbors beside it."""
    grow = (box.height * MEASURED_COLUMN_MINIMUM_ASPECT - box.width) / 2
    if grow <= 0:
        return box
    right = box.x + box.width
    left_limit, right_limit = page.x0, page.x1
    for other in others:
        if other.y >= box.y + box.height or box.y >= other.y + other.height:
            continue
        if other.x + other.width / 2 < box.x + box.width / 2:
            left_limit = max(left_limit, (other.x + other.width + box.x) / 2)
        else:
            right_limit = min(right_limit, (right + other.x) / 2)
    x0 = min(box.x, max(box.x - grow, left_limit))
    x1 = max(right, min(right + grow, right_limit))
    return BoundingBox(x0, box.y, x1 - x0, box.height)
