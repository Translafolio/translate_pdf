from pathlib import Path

import pymupdf

from ..model.constant import (
    PDF_PREVIEW_JPEG_QUALITY,
    PDF_PREVIEW_MAX_HEIGHT_PX,
    PDF_PREVIEW_WIDTH_PX,
)
from ..model.pdf_validation_error import PdfValidationError


def render_pdf_preview(input_path: Path) -> bytes:
    """Draw the first page of a validated PDF as a small JPEG."""
    try:
        with pymupdf.open(input_path) as document:
            if document.page_count < 1:
                raise PdfValidationError("Input PDF has no pages")
            page = document[0]
            width, height = page.rect.width, page.rect.height
            if width <= 0 or height <= 0:
                raise PdfValidationError("Input PDF page has no size")
            scale = min(
                PDF_PREVIEW_WIDTH_PX / width, PDF_PREVIEW_MAX_HEIGHT_PX / height
            )
            pixmap = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
            return pixmap.tobytes("jpeg", jpg_quality=PDF_PREVIEW_JPEG_QUALITY)
    except PdfValidationError:
        raise
    except (RuntimeError, ValueError, pymupdf.mupdf.FzErrorBase):
        # Native errors can contain document data; expose only a fixed reason.
        raise PdfValidationError("Input PDF could not be drawn safely") from None
