"""Find text that a detector measured on a page but the vision model did not read."""

from statistics import median

import pymupdf

from ..model.constant import (
    UNREAD_TEXT_LINE_GAP_RATIO,
    UNREAD_TEXT_MAXIMUM_COVERED_SHARE,
    UNREAD_TEXT_MINIMUM_LETTERS,
    UNREAD_TEXT_MINIMUM_SIZE_RATIO,
)
from ..model.metadata import BoundingBox, TextMetadata, TextSpan
from ..model.text_region_kind import TextRegionKind
from .detected_boxes import assign_lines, is_adjacent, reads_vertically
from .suspicious_reads import is_expected_script_reading
from .text_similarity import letter_count


def find_unread_regions(
    spans: list[TextMetadata], lines: list[TextSpan], ocr_code: str
) -> list[TextMetadata]:
    """Return a region for each group of lines outside every region that was read.

    Their text is the detector's, which misreads artwork as letters now and then.
    Small groups, ruby and text in other scripts are left out for that reason.
    """
    assigned, unowned = assign_lines(spans, lines)
    owned_sizes = [line["size"] for found in assigned for line in found]
    minimum_size = (
        median(owned_sizes) * UNREAD_TEXT_MINIMUM_SIZE_RATIO if owned_sizes else 0.0
    )
    regions: list[TextMetadata] = []
    for group in _adjacent_groups(unowned):
        region = _region(group)
        if (
            letter_count(region.text) >= UNREAD_TEXT_MINIMUM_LETTERS
            and max(line["size"] for line in group) >= minimum_size
            and is_expected_script_reading(region.text, ocr_code)
            and not any(_covers(span.bounding_box, region.bounding_box) for span in spans)
        ):
            regions.append(region)
    return regions


def insert_in_reading_order(
    spans: list[TextMetadata], region: TextMetadata
) -> list[TextMetadata]:
    """Place a region after the last one that starts above it."""
    top = region.bounding_box.y
    position = max(
        (index + 1 for index, span in enumerate(spans) if span.bounding_box.y <= top),
        default=0,
    )
    return [*spans[:position], region, *spans[position:]]


def _adjacent_groups(lines: list[TextSpan]) -> list[list[TextSpan]]:
    groups: list[list[TextSpan]] = []
    for line in lines:
        box = pymupdf.Rect(line["bbox"])
        reach = line["size"] * UNREAD_TEXT_LINE_GAP_RATIO
        beside = [group for group in groups if is_adjacent(box, group, reach)]
        merged = [line, *(other for group in beside for other in group)]
        groups = [group for group in groups if group not in beside]
        groups.append(merged)
    return groups


def _region(group: list[TextSpan]) -> TextMetadata:
    bounds = pymupdf.Rect(group[0]["bbox"])
    for line in group:
        bounds |= pymupdf.Rect(line["bbox"])
    ordered = (
        sorted(group, key=lambda line: (-line["bbox"][2], line["bbox"][1]))
        if reads_vertically(group)
        else sorted(group, key=lambda line: (line["bbox"][1], line["bbox"][0]))
    )
    size = median(line["size"] for line in group)
    return TextMetadata(
        "\n".join(line["text"] for line in ordered),
        None,
        f"{size:.3g}px",
        BoundingBox(bounds.x0, bounds.y0, bounds.width, bounds.height),
        TextRegionKind.DIALOGUE,
    )


def _covers(read: BoundingBox, region: BoundingBox) -> bool:
    width = min(read.x + read.width, region.x + region.width) - max(read.x, region.x)
    height = min(read.y + read.height, region.y + region.height) - max(read.y, region.y)
    return max(0.0, width) * max(0.0, height) > (
        region.width * region.height * UNREAD_TEXT_MAXIMUM_COVERED_SHARE
    )
