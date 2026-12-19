from dataclasses import dataclass

from .text_region_kind import TextRegionKind


@dataclass(frozen=True)
class LayoutBox:
    """A block found by layout analysis, in reading order."""

    kind: TextRegionKind | None
    bbox: tuple[float, float, float, float]
