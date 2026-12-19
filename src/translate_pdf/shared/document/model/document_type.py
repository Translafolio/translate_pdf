from enum import StrEnum


class DocumentType(StrEnum):
    """What a PDF holds, which decides how its pages are read and laid out."""

    # Comics: lettering drawn over artwork, inside speech bubbles.
    MANGA = "manga"
    # Papers, reports and books: columns of text with headings, tables and formulas.
    DOCUMENT = "document"

    @property
    def uses_visual_layout(self) -> bool:
        return True
