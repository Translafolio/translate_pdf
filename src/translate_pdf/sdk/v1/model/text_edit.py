"""Version 1 SDK model of a translation written by a person."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TextEdit:
    """Text to draw instead of the machine translation of one block.

    Attributes:
        page: The block's 1-based page of the source PDF.
        index: The block's 0-based position on the page.
        source_text: The block's text as read, which must still match.
        translation: The text to draw. It is plain text: line breaks are kept,
            and bold, italic and alignment follow the source lettering.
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
