"""Place translations on OCR boxes that were measured on the page.

A layout model only estimates positions, so it is not asked when the OCR engine
already knows where each text block is.
"""

import unicodedata
from dataclasses import replace

import cv2
import numpy as np
import pymupdf
from numpy.typing import NDArray

from ...ocr2pdf.model.metadata import BoundingBox, PageMetadata
from ...translate.model.metadata import TranslatedPageMetadata
from ..model.constant import (
    LETTERING_LINE_HEIGHT,
    MEASURED_BORDER_MARGIN,
    MEASURED_BORDER_ROW_TRIM,
    MEASURED_CJK_SIZE_RATIO,
    MEASURED_COLUMN_MINIMUM_ASPECT,
    MEASURED_FONT_STYLE,
    MEASURED_INK_CONTRAST,
    MEASURED_PIXELS_PER_POINT,
    MEASURED_TONE_DOT_SIZE,
    REFLOWED_KINDS,
)
from ..model.font_asset import FontAsset
from ..model.layout_placement import LayoutPlacement
from ..model.text2pdf_config import Text2PdfConfig
from .box_font_size import uses_non_latin_script
from .lettering_text import lettering_line_height
from .ocr_layout_fallback import build_ocr_layout_fallback


def build_measured_layout(
    page: pymupdf.Page,
    ocr_page: PageMetadata,
    translated_page: TranslatedPageMetadata,
    fonts: tuple[FontAsset, ...],
    config: Text2PdfConfig,
) -> list[LayoutPlacement]:
    """Return one placement per OCR box, erasing exactly that box.

    Text whose translation is unchanged, such as "!?", keeps the source lettering.
    """
    placements = [
        placement
        for placement in build_ocr_layout_fallback(
            page, ocr_page, translated_page, fonts, config
        )
        if config.redraw_unchanged
        or not _is_unchanged(translated_page, placement.span_ids[0])
    ]
    boxes = [span.bounding_box for span in ocr_page.text]
    gray = _grayscale(page)
    widened: list[LayoutPlacement] = []
    for placement in placements:
        span_id = placement.span_ids[0]
        text = translated_page.text[span_id].translation.translation
        box = placement.bounding_box
        size = placement.font_size
        if not uses_non_latin_script(text):
            box = _widen_column(box, boxes[:span_id] + boxes[span_id + 1 :], page.rect)
            box = _stop_at_borders(
                box,
                placement.bounding_box,
                _lettering_free(gray, boxes),
                placement.background_color,
            )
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
                line_height=lettering_line_height(text, LETTERING_LINE_HEIGHT),
                reflow=ocr_page.text[span_id].kind in REFLOWED_KINDS,
            )
        )
    return widened


def _is_unchanged(translated_page: TranslatedPageMetadata, span_id: int) -> bool:
    translation = translated_page.text[span_id].translation
    # Compare "!" with the full-width "！" the source uses.
    return _normalized(translation.translation) == _normalized(translation.source_text)


def _normalized(text: str) -> str:
    return unicodedata.normalize("NFKC", text).strip()


def _grayscale(page: pymupdf.Page) -> NDArray[np.uint8]:
    pixmap = page.get_pixmap(
        matrix=pymupdf.Matrix(MEASURED_PIXELS_PER_POINT, MEASURED_PIXELS_PER_POINT),
        colorspace=pymupdf.csGRAY,
        alpha=False,
        annots=False,
    )
    # Copy, since the pixmap owns the sample memory and is freed on return.
    return (
        np.frombuffer(pixmap.samples_mv, dtype=np.uint8)
        .reshape(pixmap.height, pixmap.width)
        .copy()
    )


def _lettering_free(
    gray: NDArray[np.uint8], boxes: list[BoundingBox]
) -> NDArray[np.uint8]:
    """Return the page with every OCR box, glyph overhang included, made blank.

    Source lettering is not a border, so it must not stop a widened box.
    """
    blank = gray.copy()
    scale = MEASURED_PIXELS_PER_POINT
    margin = MEASURED_BORDER_MARGIN
    for box in boxes:
        blank[
            max(0, int((box.y - margin) * scale)) : int(
                (box.y + box.height + margin) * scale
            )
            + 1,
            max(0, int((box.x - margin) * scale)) : int(
                (box.x + box.width + margin) * scale
            )
            + 1,
        ] = 255
    return blank


def _stop_at_borders(
    widened: BoundingBox,
    source: BoundingBox,
    gray: NDArray[np.uint8],
    background: str,
) -> BoundingBox:
    """Pull a widened box back from the first bubble border or artwork on each side.

    Only the columns gained by widening are checked, over the middle of the box's
    rows: centered lettering leaves the corners empty, where an oval bubble's
    border curves inward.
    """
    scale = MEASURED_PIXELS_PER_POINT
    height, width = gray.shape
    trim = widened.height * MEASURED_BORDER_ROW_TRIM
    top = max(0, int((widened.y + trim) * scale))
    bottom = min(height, int((widened.y + widened.height - trim) * scale) + 1)
    if top >= bottom:
        return widened
    paper = int(background[1:3], 16) * 0.299 + int(background[3:5], 16) * 0.587
    paper += int(background[5:7], 16) * 0.114
    ink = _without_tone(gray[top:bottom] < paper - MEASURED_INK_CONTRAST).any(axis=0)
    margin = MEASURED_BORDER_MARGIN
    left = widened.x
    for column in range(min(width, int(source.x * scale)) - 1, -1, -1):
        if column < widened.x * scale:
            break
        if ink[column]:
            left = min(source.x, column / scale + margin)
            break
    right = widened.x + widened.width
    for column in range(max(0, int((source.x + source.width) * scale)), width):
        if column > right * scale:
            break
        if ink[column]:
            right = max(source.x + source.width, column / scale - margin)
            break
    return BoundingBox(left, widened.y, right - left, widened.height)


def _without_tone(ink: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Return the ink without its screentone dots, which do not bound a text."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        ink.astype(np.uint8), connectivity=8, ltype=cv2.CV_32S
    )
    size = MEASURED_TONE_DOT_SIZE * MEASURED_PIXELS_PER_POINT
    large = (stats[:, cv2.CC_STAT_WIDTH] > size) | (stats[:, cv2.CC_STAT_HEIGHT] > size)
    large[0] = False
    return np.asarray(large[labels], dtype=np.bool_)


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
