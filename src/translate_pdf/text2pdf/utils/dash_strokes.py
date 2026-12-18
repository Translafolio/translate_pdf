"""Stretch text boxes over the long dashes that end their lines.

Detectors stop partway along a dash, so its end would survive the erasure.
"""

import re
from dataclasses import replace

import cv2
import numpy as np
import pymupdf
from numpy.typing import NDArray

from ...ocr2pdf.model.metadata import BoundingBox, PageMetadata
from ..model.constant import (
    DASH_END_PATTERN,
    DASH_INK_DARKNESS,
    DASH_MAXIMUM_GAP_RATIO,
    DASH_MAXIMUM_LENGTH_RATIO,
    DASH_MAXIMUM_THICKNESS_RATIO,
    DASH_MINIMUM_ASPECT,
    DASH_PIXELS_PER_POINT,
)
from .ocr_layout_fallback import _read_font_size

_DASH_END = re.compile(DASH_END_PATTERN, re.MULTILINE)


def cover_dash_strokes(page: pymupdf.Page, ocr_page: PageMetadata) -> PageMetadata:
    """Return the page's text with boxes that reach the end of their dashes."""
    if not any(_DASH_END.search(span.text) for span in ocr_page.text):
        return ocr_page
    scale = DASH_PIXELS_PER_POINT
    pixmap = page.get_pixmap(
        matrix=pymupdf.Matrix(scale, scale),
        colorspace=pymupdf.csGRAY,
        alpha=False,
        annots=False,
    )
    gray = np.frombuffer(pixmap.samples_mv, dtype=np.uint8).reshape(
        pixmap.height, pixmap.width
    )
    ink = (gray < DASH_INK_DARKNESS).astype(np.uint8)
    boxes = [span.bounding_box for span in ocr_page.text]
    spans = [
        replace(
            span,
            bounding_box=_stretched(
                ink,
                span.bounding_box,
                _read_font_size(span.font_size),
                boxes[:index] + boxes[index + 1 :],
            ),
        )
        if _DASH_END.search(span.text)
        else span
        for index, span in enumerate(ocr_page.text)
    ]
    return replace(ocr_page, text=spans)


def _stretched(
    ink: NDArray[np.uint8], box: BoundingBox, size: float, others: list[BoundingBox]
) -> BoundingBox:
    """Return a box grown along its lines to the end of the dashes crossing its edge."""
    if box.height > box.width:
        end = _dash_end(ink, box, size)
        stretched = BoundingBox(box.x, box.y, box.width, end - box.y)
    else:
        sideways = BoundingBox(box.y, box.x, box.height, box.width)
        end = _dash_end(ink.T, sideways, size)
        stretched = BoundingBox(box.x, box.y, end - box.x, box.height)
    area = _rect(stretched)
    # Another text in the way means the stroke is not this text's dash.
    if any(
        area.intersects(_rect(other)) and not _rect(box).intersects(_rect(other))
        for other in others
    ):
        return box
    return stretched


def _dash_end(ink: NDArray[np.uint8], box: BoundingBox, size: float) -> float:
    """Return how far down the thin strokes at a box's lower edge reach."""
    scale = DASH_PIXELS_PER_POINT
    bottom = box.y + box.height
    # Look a little above the edge too, as a dash may start right at it.
    top_row = max(0, round((bottom - size * DASH_MAXIMUM_GAP_RATIO) * scale))
    last_row = round((bottom + size * DASH_MAXIMUM_LENGTH_RATIO) * scale)
    left = max(0, round(box.x * scale))
    crop = ink[top_row:last_row, left : round((box.x + box.width) * scale)]
    if not crop.size:
        return bottom
    count, _, stats, _ = cv2.connectedComponentsWithStats(
        np.ascontiguousarray(crop), connectivity=8, ltype=cv2.CV_32S
    )
    edge = round(bottom * scale) - top_row
    gap = size * DASH_MAXIMUM_GAP_RATIO * scale
    thickness = size * DASH_MAXIMUM_THICKNESS_RATIO * scale
    marks = sorted(
        (
            [int(value) for value in stats[label][:4]]
            for label in range(1, count)
            if 0 < stats[label][0]
            and stats[label][0] + stats[label][2] < crop.shape[1]
            and stats[label][1] + stats[label][3] < crop.shape[0]
            and stats[label][2] <= thickness
        ),
        key=lambda mark: mark[1],
    )
    end = edge
    for x, y, width, height in marks:
        if y > edge + gap or y + height <= end or height < width * DASH_MINIMUM_ASPECT:
            continue
        end = y + height
        # Dots may follow the dash, as in "――……".
        for dot_x, dot_y, dot_width, dot_height in marks:
            apart = abs(dot_x + dot_width / 2 - x - width / 2)
            if end <= dot_y <= end + gap and apart <= thickness:
                end = dot_y + dot_height
    return bottom if end == edge else (top_row + end) / scale


def _rect(box: BoundingBox) -> pymupdf.Rect:
    return pymupdf.Rect(box.x, box.y, box.x + box.width, box.y + box.height)
