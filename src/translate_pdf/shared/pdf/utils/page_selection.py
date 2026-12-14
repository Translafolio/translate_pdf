"""Build a PDF holding only the selected pages of another PDF."""

from collections.abc import Sequence
from pathlib import Path

import pymupdf

from ..model.pdf_validation_error import PdfValidationError


def select_pdf_pages(source_pdf: Path, pages: Sequence[int], destination: Path) -> Path:
    """Write the 1-based ``pages`` of ``source_pdf``, in page order, to ``destination``.

    The file keeps the source's name and metadata, so the series can still be
    recognized from them. The same selection always produces the same bytes,
    so OCR, translation and final PDF caches are reused across runs.

    Raises:
        PdfValidationError: If a page does not exist in the source PDF.
    """
    selected = sorted(set(pages))
    with pymupdf.open(source_pdf) as source:
        missing = [page for page in selected if not 1 <= page <= source.page_count]
        if missing:
            raise PdfValidationError(
                f"Selected pages are not in the PDF, which has {source.page_count} "
                f"pages: {', '.join(str(page) for page in missing)}"
            )
        with pymupdf.open() as subset:
            for page in selected:
                subset.insert_pdf(source, from_page=page - 1, to_page=page - 1)
            subset.set_metadata(source.metadata or {})
            content = subset.tobytes(garbage=3, deflate=True, no_new_id=True)
    destination.mkdir(parents=True, exist_ok=True)
    selected_pdf = destination / source_pdf.name
    selected_pdf.write_bytes(content)
    return selected_pdf
