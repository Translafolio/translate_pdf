"""Version 1 SDK model of one translated text block."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TextBlock:
    """A piece of text that a run read and translated, where the PDF shows it.

    Attributes:
        page: The 1-based page of the source PDF.
        index: The 0-based position on the page, in reading order.
        source_text: The text as read, without marks for styles and formulas.
        translation: The machine translation, without such marks.
        x: Left edge, in PDF points from the left of the page.
        y: Top edge, in PDF points from the top of the page.
        width: Width in PDF points.
        height: Height in PDF points.
    """

    page: int
    index: int
    source_text: str
    translation: str
    x: float
    y: float
    width: float
    height: float
