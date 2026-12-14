from typing import TypedDict


class BoxRecord(TypedDict):
    x: float
    y: float
    width: float
    height: float


class PlacementRecord(TypedDict):
    """One entry of the "placements" list in a visual page plan."""

    span_ids: tuple[int, ...]
    bounding_box: BoxRecord
