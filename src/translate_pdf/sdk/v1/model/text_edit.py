"""Version 1 SDK model of a translation written by a person."""

import re
from dataclasses import KW_ONLY, dataclass
from math import isfinite

from .constant import TEXT_EDIT_MAX_LENGTH


@dataclass(frozen=True)
class TextEdit:
    """Text to draw instead of the machine translation of one block.

    Attributes:
        page: The block's 1-based page of the source PDF.
        index: Zero-based position, or None for a new box with empty source_text.
        source_text: The ``source_text`` of its ``TextBlock``, which must still match.
        translation: The text to draw, of at most 20,000 characters. It is plain
            text: line breaks are kept, and bold, italic and alignment follow the
            source lettering. In a ``DOCUMENT``, formulas and styled words that the
            edit leaves unchanged stay as printed, and ``<b>``, ``<i>``, ``<sub>``
            and ``<sup>`` style the text up to their closing tag.
        bbox: Optional left, top, width and height in unrotated PDF points.
        background_enabled: Draw a backing behind this passage.
        background_color: Backing color as #RRGGBB.
        background_opacity: Backing opacity between zero and one.
        text_opacity: Lettering opacity between zero and one.
        font_size: Optional point size before fitting to the box.
        show_original: Preserve the source passage instead of drawing a translation.
    """

    page: int
    index: int | None
    source_text: str
    translation: str
    _: KW_ONLY
    bbox: tuple[float, float, float, float] | None = None
    background_enabled: bool | None = None
    background_color: str | None = None
    background_opacity: float | None = None
    text_opacity: float | None = None
    font_size: float | None = None
    show_original: bool | None = None

    def __post_init__(self) -> None:
        """Validate the position and the text."""
        if isinstance(self.page, bool) or not isinstance(self.page, int):
            raise TypeError("page must be an integer")
        if self.index is not None and (
            isinstance(self.index, bool) or not isinstance(self.index, int)
        ):
            raise TypeError("index must be an integer")
        if self.page < 1:
            raise ValueError("page must be at least 1")
        if self.index is not None and self.index < 0:
            raise ValueError("index must not be negative")
        if not isinstance(self.source_text, str):
            raise TypeError("source_text must be a string")
        if not isinstance(self.translation, str):
            raise TypeError("translation must be a string")
        if not self.translation.strip():
            raise ValueError("translation must not be blank")
        if len(self.translation) > TEXT_EDIT_MAX_LENGTH:
            raise ValueError(
                f"translation must be at most {TEXT_EDIT_MAX_LENGTH} characters"
            )
        if self.index is None and (self.bbox is None or self.source_text != ""):
            raise ValueError("New boxes require a bbox and empty source_text")
        if self.bbox is not None:
            x, y, width, height = self.bbox
            if (
                not all(isfinite(n) for n in self.bbox)
                or min(x, y) < 0
                or min(width, height) <= 0
            ):
                raise ValueError("Invalid text box dimensions")
        if self.background_color is not None and not re.fullmatch(
            r"#[a-fA-F0-9]{6}", self.background_color
        ):
            raise ValueError("background_color must be #RRGGBB")
        for opacity in (self.background_opacity, self.text_opacity):
            if opacity is not None and not 0 <= opacity <= 1:
                raise ValueError("Opacity must be between zero and one")
        if self.font_size is not None and (
            isinstance(self.font_size, bool) or not 1 <= self.font_size <= 512
        ):
            raise ValueError("Font size must be between 1 and 512 points")
        if self.show_original is not None and not isinstance(self.show_original, bool):
            raise TypeError("show_original must be a boolean")
