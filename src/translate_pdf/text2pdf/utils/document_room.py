"""Find the free space around a block that its translation may use."""

import pymupdf

from ..model.constant import DOCUMENT_BLOCK_GAP_RATIO, DOCUMENT_SIDE_GAP_RATIO
from ..model.document_block import DocumentBlock

type Box = tuple[float, float, float, float]


def page_obstacles(page: pymupdf.Page, boxes: list[Box]) -> list[Box]:
    """Return what a translation must not cover: text, pictures and drawn lines."""
    drawn = [pymupdf.Rect(image["bbox"]) for image in page.get_image_info()]
    drawn += [pymupdf.Rect(drawing["rect"]) for drawing in page.get_cdrawings()]
    obstacles = list(boxes)
    for rect in drawn:
        center = ((rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2)
        # A rule inside a block, such as an underline, goes away with its text.
        if not any(
            x0 <= center[0] <= x1
            and y0 - 1 <= center[1] <= y1 + 1
            and rect.width <= x1 - x0 + 2
            and rect.height <= y1 - y0 + 2
            for x0, y0, x1, y1 in boxes
        ):
            obstacles.append((rect.x0, rect.y0, rect.x1, rect.y1))
    return obstacles


def block_room(
    block: DocumentBlock,
    boxes: list[Box],
    obstacles: list[Box],
) -> Box:
    """Return the area a block may fill, starting where its source starts."""
    x0, y0, x1, y1 = block.bbox
    side_gap = block.size * DOCUMENT_SIDE_GAP_RATIO
    if block.rows == 1:
        left, right = _side_limits(block, boxes, obstacles, side_gap)
        if block.alignment == "center":
            center = (x0 + x1) / 2
            half = max(min(center - left, right - center), (x1 - x0) / 2)
            x0, x1 = center - half, center + half
        else:
            x1 = max(x1, right)
    bottom = max(box[3] for box in boxes)
    for other in obstacles:
        if other == block.bbox or other[2] <= x0 or other[0] >= x1:
            continue
        if other[1] >= y1 - 1:
            bottom = min(bottom, other[1] - block.size * DOCUMENT_BLOCK_GAP_RATIO)
        elif _holds(other, block.bbox):
            # A frame or a colored panel around the text.
            bottom = min(bottom, other[3] - block.size * DOCUMENT_BLOCK_GAP_RATIO)
    return x0, y0, x1, max(y1, bottom)


def _side_limits(
    block: DocumentBlock, boxes: list[Box], obstacles: list[Box], gap: float
) -> tuple[float, float]:
    """Return how far a lone row may reach: its column, or the next item beside it."""
    x0, y0, x1, y1 = block.bbox
    center = (x0 + x1) / 2
    column = [
        box for box in boxes if box != block.bbox and box[0] <= center <= box[2]
    ] or boxes
    left = min(x0, *(box[0] for box in column))
    right = max(x1, *(box[2] for box in column))
    for other in obstacles:
        if other == block.bbox or other[3] <= y0 or other[1] >= y1:
            continue
        if other[0] >= x1 - 1:
            right = min(right, other[0] - gap)
        elif other[2] <= x0 + 1:
            left = max(left, other[2] + gap)
        elif _holds(other, block.bbox):
            left, right = max(left, other[0] + gap), min(right, other[2] - gap)
    return min(left, x0), max(right, x1)


def _holds(outer: Box, inner: Box) -> bool:
    return (
        outer[0] <= inner[0] + 1
        and outer[1] <= inner[1] + 1
        and outer[2] >= inner[2] - 1
        and outer[3] >= inner[3] - 1
    )
