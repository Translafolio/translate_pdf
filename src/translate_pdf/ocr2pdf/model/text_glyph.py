from dataclasses import dataclass


@dataclass(frozen=True)
class TextGlyph:
    """One printed character. ``run`` numbers the style run it belongs to."""

    text: str
    font: str
    size: float
    bbox: tuple[float, float, float, float]
    baseline: float
    run: int
    block: int
    horizontal: bool
    color: int = 0
    flags: int = 0
