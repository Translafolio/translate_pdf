"""Put freshly rendered pages into an earlier rendered PDF."""

from collections.abc import Iterable

import pymupdf

from ..model.rendered_pdf import RenderedPdf

# What a page shows. The rest, such as its links, is the same in both PDFs.
_PAGE_KEYS = ("Contents", "Resources", "MediaBox", "CropBox")


def replace_pages(
    base_pdf: bytes, rendered_pdf: bytes, pages: Iterable[int]
) -> RenderedPdf:
    """Return ``base_pdf`` with its 1-based ``pages`` taken from ``rendered_pdf``.

    Both show the same source PDF. The pages stay in place and only what they show is
    replaced, so links, outlines and form fields keep working.

    Raises:
        ValueError: If the PDFs have different page counts or a page is missing.
    """
    with (
        pymupdf.open(stream=base_pdf, filetype="pdf") as base,
        pymupdf.open(stream=rendered_pdf, filetype="pdf") as rendered,
    ):
        if base.page_count != rendered.page_count:
            raise ValueError("The earlier PDF has a different number of pages")
        page_count = base.page_count
        for page in sorted(set(pages)):
            index = page - 1
            if not 0 <= index < page_count:
                raise ValueError(f"Page number is outside the PDF: {page}")
            _replace_page(base, rendered, index)
        return RenderedPdf(
            content=base.tobytes(garbage=4, deflate=True),
            page_count=base.page_count,
        )


def _replace_page(
    base: pymupdf.Document, rendered: pymupdf.Document, index: int
) -> None:
    if base[index].rotation != rendered[index].rotation:
        # Drawing text on a turned page removes its rotation, and moves its links.
        base[index].remove_rotation()
        rendered[index].remove_rotation()
    base.insert_pdf(
        rendered, from_page=index, to_page=index, links=False, annots=False, widgets=False
    )
    last = base.page_count - 1
    shown, page = base.page_xref(last), base.page_xref(index)
    for key in _PAGE_KEYS:
        base.xref_set_key(page, key, base.xref_get_key(shown, key)[1])
    base.delete_page(last)
