"""An explicit user placement that bypasses automatic layout."""

from dataclasses import dataclass

from ...ocr2pdf.model.metadata import BoundingBox


@dataclass(frozen=True)
class ManualBox:
    index: int | None
    bounds: BoundingBox
    text: str
    background: str | None
    background_opacity: float
    text_opacity: float
    font_size: float
    font_family: str
    show_original: bool = False
