"""Order and group the lines an OCR engine detects on a vertically written page."""

from statistics import median

from ..model.constant import (
    VERTICAL_COLUMN_MAXIMUM_GAP_RATIO,
    VERTICAL_COLUMN_MINIMUM_OVERLAP_RATIO,
    VERTICAL_COLUMN_MINIMUM_WIDTH_RATIO,
    VERTICAL_LINE_MINIMUM_ASPECT,
)
from ..model.metadata import TextSpan


def is_vertical_page(lines: list[TextSpan]) -> bool:
    """Return whether most detected characters are printed in columns."""
    in_columns = sum(len(line["text"]) for line in lines if _is_column(line))
    return in_columns > sum(len(line["text"]) for line in lines) - in_columns


def read_vertical_page(lines: list[TextSpan]) -> list[TextSpan]:
    """Return one span per text block, in right-to-left reading order.

    Neighboring columns belong to one block. Lines wider than tall, such as a
    horizontal watermark, stay on their own.
    """
    groups: list[list[TextSpan]] = []
    for line in lines:
        joined, apart = [line], []
        for group in groups:
            if any(_are_neighbors(line, other) for other in group):
                joined.extend(group)
            else:
                apart.append(group)
        groups = [*apart, joined]
    return _reading_order([_join_columns(group) for group in groups])


def _is_column(line: TextSpan) -> bool:
    x0, y0, x1, y1 = line["bbox"]
    return len(line["text"]) > 1 and y1 - y0 >= (x1 - x0) * VERTICAL_LINE_MINIMUM_ASPECT


def _are_neighbors(first: TextSpan, second: TextSpan) -> bool:
    ax0, ay0, ax1, ay1 = first["bbox"]
    bx0, by0, bx1, by1 = second["bbox"]
    widths = (ax1 - ax0, bx1 - bx0)
    heights = (ay1 - ay0, by1 - by0)
    # A single character is about square, so it can still be a short column.
    if any(
        width > height * VERTICAL_LINE_MINIMUM_ASPECT
        for width, height in zip(widths, heights, strict=True)
    ):
        return False
    gap = max(ax0, bx0) - min(ax1, bx1)
    overlap = min(ay1, by1) - max(ay0, by0)
    return (
        gap <= min(widths) * VERTICAL_COLUMN_MAXIMUM_GAP_RATIO
        and overlap >= min(heights) * VERTICAL_COLUMN_MINIMUM_OVERLAP_RATIO
        # Much narrower columns are reading aids, not part of the sentence.
        and min(widths) >= max(widths) * VERTICAL_COLUMN_MINIMUM_WIDTH_RATIO
    )


def _center_x(line: TextSpan) -> float:
    return (line["bbox"][0] + line["bbox"][2]) / 2


def _join_columns(columns: list[TextSpan]) -> TextSpan:
    if len(columns) == 1:
        return columns[0]
    ordered = sorted(columns, key=_center_x, reverse=True)
    return {
        "text": "".join(column["text"] for column in ordered),
        "font": ordered[0]["font"],
        "size": median(column["size"] for column in ordered),
        "bbox": (
            min(column["bbox"][0] for column in ordered),
            min(column["bbox"][1] for column in ordered),
            max(column["bbox"][2] for column in ordered),
            max(column["bbox"][3] for column in ordered),
        ),
    }


def _reading_order(blocks: list[TextSpan]) -> list[TextSpan]:
    """Order rows from top to bottom and the blocks of each row right to left."""
    rows: list[list[TextSpan]] = []
    for block in sorted(blocks, key=lambda item: item["bbox"][1]):
        if rows and block["bbox"][1] <= (rows[-1][0]["bbox"][1] + rows[-1][0]["bbox"][3]) / 2:
            rows[-1].append(block)
        else:
            rows.append([block])
    return [
        block for row in rows for block in sorted(row, key=_center_x, reverse=True)
    ]
