from dataclasses import dataclass

from ...ocr2pdf.model.text_region_kind import TextRegionKind


@dataclass(frozen=True)
class DocumentBlock:
    """A translated block of a document page, in the style of its source.

    ``bbox`` hugs the source letters and ``baseline`` is that of its first row.
    ``line_height`` is the row pitch in font sizes. ``indent`` moves the first row
    and ``hanging`` every other one.
    """

    span_id: int
    kind: TextRegionKind | None
    text: str
    bbox: tuple[float, float, float, float]
    baseline: float
    rows: int
    size: float
    line_height: float
    family: str
    bold: bool
    italic: bool
    color: str
    alignment: str
    indent: float = 0.0
    hanging: float = 0.0
