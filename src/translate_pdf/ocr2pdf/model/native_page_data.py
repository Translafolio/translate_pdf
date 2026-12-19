"""Shape of the page dictionary PyMuPDF returns, with the geometry of each glyph."""

from typing import TypedDict


class NativeGlyph(TypedDict):
    c: str
    origin: tuple[float, float]
    bbox: tuple[float, float, float, float]


class NativeTextSpan(TypedDict):
    font: str
    size: float
    color: int
    flags: int
    chars: list[NativeGlyph]


class NativeTextLine(TypedDict, total=False):
    dir: tuple[float, float]
    spans: list[NativeTextSpan]


class NativeTextBlock(TypedDict, total=False):
    lines: list[NativeTextLine]


class NativePageData(TypedDict):
    blocks: list[NativeTextBlock]
