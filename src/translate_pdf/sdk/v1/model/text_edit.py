"""Version 1 SDK model of a translation written by a person."""

from dataclasses import dataclass

from .constant import TEXT_EDIT_MAX_LENGTH


@dataclass(frozen=True)
class TextEdit:
    """Text to draw instead of the machine translation of one block.

    Attributes:
        page: The block's 1-based page of the source PDF.
        index: The block's 0-based position on the page.
        source_text: The ``source_text`` of its ``TextBlock``, which must still match.
        translation: The text to draw, of at most 20,000 characters. It is plain
            text: line breaks are kept, and bold, italic and alignment follow the
            source lettering. In a ``DOCUMENT``, formulas and styled words that the
            edit leaves unchanged stay as printed, and ``<b>``, ``<i>``, ``<sub>``
            and ``<sup>`` style the text up to their closing tag.
    """

    page: int
    index: int
    source_text: str
    translation: str

    def __post_init__(self) -> None:
        """Validate the position and the text."""
        if isinstance(self.page, bool) or not isinstance(self.page, int):
            raise TypeError("page must be an integer")
        if isinstance(self.index, bool) or not isinstance(self.index, int):
            raise TypeError("index must be an integer")
        if self.page < 1:
            raise ValueError("page must be at least 1")
        if self.index < 0:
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
