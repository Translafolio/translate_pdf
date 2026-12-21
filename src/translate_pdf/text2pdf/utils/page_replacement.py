"""Put freshly rendered pages into an earlier rendered PDF."""

from collections.abc import Iterable

import pymupdf

from ..model.rendered_pdf import RenderedPdf


def replace_pages(
    base_pdf: bytes, rendered_pdf: bytes, pages: Iterable[int]
) -> RenderedPdf:
    """Return ``base_pdf`` with its 1-based ``pages`` taken from ``rendered_pdf``.

    Raises:
        ValueError: If the PDFs have different page counts or a page is missing.
    """
    with (
        pymupdf.open(stream=base_pdf, filetype="pdf") as base,
        pymupdf.open(stream=rendered_pdf, filetype="pdf") as rendered,
    ):
        if base.page_count != rendered.page_count:
            raise ValueError("The earlier PDF has a different number of pages")
        for page in sorted(set(pages)):
            index = page - 1
            if not 0 <= index < base.page_count:
                raise ValueError(f"Page number is outside the PDF: {page}")
            base.insert_pdf(rendered, from_page=index, to_page=index, start_at=index)
            base.delete_page(index + 1)
        return RenderedPdf(
            content=base.tobytes(garbage=4, deflate=True),
            page_count=base.page_count,
        )
