from dataclasses import dataclass

from ...ocr2pdf.model.metadata import Ocr2PdfMetadata
from ...translate.model.metadata import TranslationMetadata
from .run_page_selection import RunPageSelection


@dataclass(frozen=True)
class RenderedRun:
    """What a stored final PDF was rendered from.

    ``source_sha256`` is of the PDF that the steps read, with only the selected pages.
    ``has_marks`` tells that styles and formulas are marked in the text.
    """

    run_id: int
    source_sha256: str
    has_marks: bool
    pages: RunPageSelection
    ocr: Ocr2PdfMetadata
    translation: TranslationMetadata

    def step_page(self, source_page: int) -> int | None:
        """Return the steps' number of a translated source page, or None."""
        page = self.pages.step_page(source_page)
        translated = {translated_page.page for translated_page in self.translation.data}
        return page if page in translated else None
