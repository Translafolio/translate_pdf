from dataclasses import dataclass


@dataclass(frozen=True)
class TextFragment:
    """A run of text in one style, as printed on one line of a page.

    ``bbox`` hugs the letters. ``baseline`` is the line they stand on. ``block``
    numbers the group of lines the source reports the run in. ``formula`` marks an
    inline formula, whose printed form is kept instead of its text. ``color`` is an
    RGB number and ``flags`` are the font flags of PyMuPDF.
    """

    text: str
    font: str
    size: float
    bbox: tuple[float, float, float, float]
    baseline: float
    block: int
    horizontal: bool = True
    formula: bool = False
    color: int = 0
    flags: int = 0
