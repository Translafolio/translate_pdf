from enum import StrEnum


class TextRegionKind(StrEnum):
    """Visual role of an OCR text region on a page."""

    DIALOGUE = "dialogue"
    NARRATION = "narration"
    SOUND_EFFECT = "sound_effect"
    SIGN = "sign"
    LOGO = "logo"
    WATERMARK = "watermark"
    OTHER = "other"
    # Roles of the blocks of a document page, such as a paper or a book.
    TITLE = "title"
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST_ITEM = "list_item"
    CAPTION = "caption"
    FOOTNOTE = "footnote"
    PAGE_HEADER = "page_header"
    PAGE_FOOTER = "page_footer"
    TABLE = "table"
    FORMULA = "formula"
    FIGURE = "figure"
    CODE = "code"
    REFERENCE = "reference"
