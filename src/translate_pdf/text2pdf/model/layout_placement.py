from dataclasses import dataclass
from typing import Literal

from ...ocr2pdf.model.metadata import BoundingBox


@dataclass(frozen=True)
class LayoutPlacement:
    span_ids: tuple[int, ...]
    bounding_box: BoundingBox
    erase_regions: tuple[BoundingBox, ...]
    font_index: int
    font_size: float
    text_color: str
    background_color: str
    alignment: Literal["left", "center", "right", "justify"]
    bold: bool
    italic: bool
    rotation: int
    # Line pitch as a multiple of the font size; None uses the font's own.
    line_height: float | None = None
    # Whether source line breaks are dropped so the text wraps to its box.
    reflow: bool = False
