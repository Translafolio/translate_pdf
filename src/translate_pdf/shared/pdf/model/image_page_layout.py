from dataclasses import dataclass
from enum import StrEnum


class PageSize(StrEnum):
    A4 = "a4"
    LETTER = "letter"
    LEGAL = "legal"


class PageMargin(StrEnum):
    NONE = "none"
    SMALL = "small"
    LARGE = "large"


@dataclass(frozen=True)
class ImagePageLayout:
    """The pages that hold the pictures of a PDF."""

    page_size: PageSize
    landscape: bool
    margin: PageMargin
