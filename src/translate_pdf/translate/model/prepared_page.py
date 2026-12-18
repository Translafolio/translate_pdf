from dataclasses import dataclass, field

from ...ocr2pdf.model.metadata import PageMetadata


@dataclass(frozen=True)
class PreparedPage:
    """A page as it is sent to the model.

    ``page`` keeps the position of every span and blanks those that are not sent.
    ``protected`` maps each mark in the text to what it stands for, ``joined`` maps
    a paragraph to all the spans it is printed in, and ``prompt`` holds the extra
    instructions. Pages of comics are sent as they are, with nothing to add.
    """

    page: PageMetadata
    prompt: str = ""
    protected: dict[str, str] = field(default_factory=dict)
    joined: dict[int, tuple[int, ...]] = field(default_factory=dict)
