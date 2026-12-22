from dataclasses import dataclass


@dataclass(frozen=True)
class PdfImage:
    """A picture of a PDF as it is stored, and the size in points it is shown in."""

    xref: int
    mask_xref: int
    width: int
    height: int
    bits: int
    color_space: str
    filter_name: str
    shown_width: float
    shown_height: float
