"""Merge, split, compress, rotate and rearrange PDFs.

Page numbers are 1-based. A destination must not be one of the sources.
"""

import shutil
from collections.abc import Sequence
from pathlib import Path

import pymupdf

from ..model.constant import PDF_COMPRESSED_GARBAGE_LEVEL
from ..model.image_quality import ImageQuality
from ..model.page_range_error import PageRangeError
from ..model.pdf_compression import PdfCompression
from ..model.pdf_validation_error import PdfValidationError
from .font_subsetting import can_subset_fonts
from .image_compression import compress_images
from .page_arrangement import keep_pages
from .pdf_file import check_page_limit, open_pdf, safe_pdf_errors, write_pdf
from .pdf_merging import OutlineEntry, append_pdf

_IMAGE_QUALITIES = {
    PdfCompression.LOW: ImageQuality(dpi=220, jpeg_quality=85),
    PdfCompression.MEDIUM: ImageQuality(dpi=150, jpeg_quality=70),
    PdfCompression.HIGH: ImageQuality(dpi=100, jpeg_quality=45),
}


def merge_pdfs(sources: Sequence[Path], destination: Path) -> int:
    """Write the pages of all ``sources``, in order, and return the page count.

    Links, form fields, layers and outlines keep working. The metadata comes from the
    first source.

    Raises:
        PdfValidationError: If a source can't be used or the result is too large.
    """
    if not sources:
        raise PdfValidationError("Merging needs at least one PDF")
    with safe_pdf_errors(), pymupdf.open() as merged:
        # Reading the page counts first refuses too many pages before copying any.
        page_count = 0
        for source in sources:
            with open_pdf(source) as document:
                page_count += document.page_count
        check_page_limit(page_count)
        outline: list[OutlineEntry] = []
        for source in sources:
            with open_pdf(source) as document:
                if not merged.page_count:
                    merged.set_metadata(document.metadata or {})
                outline.extend(append_pdf(merged, document))
        merged.set_toc(outline)
        return write_pdf(merged, destination)


def split_pdf(
    source: Path, ranges: Sequence[tuple[int, int]], destination: Path
) -> tuple[Path, ...]:
    """Write one PDF for each inclusive range of pages into the directory ``destination``.

    The files are returned in the order of ``ranges``, which is also their order by name.

    Raises:
        PageRangeError: If a range is empty or has pages that the PDF doesn't have.
        PdfValidationError: If the source can't be used or a result is too large.
    """
    if not ranges:
        raise PageRangeError("At least one range must be selected")
    with safe_pdf_errors(), open_pdf(source) as document:
        for first, last in ranges:
            # Only the ends are compared, as a wrong range can be endlessly long.
            if not 1 <= first <= last <= document.page_count:
                raise PageRangeError("Selected pages are not in the PDF")
    selections = [range(first, last + 1) for first, last in ranges]
    destination.mkdir(parents=True, exist_ok=True)
    digits = max(3, len(str(len(selections))))
    parts: list[Path] = []
    for number, pages in enumerate(selections, start=1):
        part = destination / f"{number:0{digits}}_pages-{pages[0]}-{pages[-1]}.pdf"
        arrange_pdf(source, pages, part)
        parts.append(part)
    return tuple(parts)


def compress_pdf(source: Path, level: PdfCompression, destination: Path) -> int:
    """Write a smaller version of ``source`` and return its page count.

    Pictures get fewer pixels and a lower quality. If that doesn't make the PDF smaller,
    its bytes are copied unchanged.

    Raises:
        PdfValidationError: If the source can't be used.
    """
    with safe_pdf_errors():
        subset_fonts = can_subset_fonts(source)
        with open_pdf(source) as document:
            compress_images(document, _IMAGE_QUALITIES[level])
            if subset_fonts:
                document.subset_fonts()
            page_count = write_pdf(
                document,
                destination,
                garbage=PDF_COMPRESSED_GARBAGE_LEVEL,
                keeps_id=True,
            )
            is_damaged = document.is_repaired
    # The bytes of a damaged source would not pass validation, but the new ones do.
    if not is_damaged and destination.stat().st_size >= source.stat().st_size:
        shutil.copyfile(source, destination)
    return page_count


def rotate_pdf(
    source: Path, quarter_turns: int, pages: Sequence[int] | None, destination: Path
) -> int:
    """Turn ``pages``, or all pages, clockwise and return the page count.

    The turns are added to the rotation that a page already has.

    Raises:
        PageRangeError: If ``pages`` is empty or has pages that the PDF doesn't have.
        PdfValidationError: If the source can't be used.
    """
    with safe_pdf_errors(), open_pdf(source) as document:
        if pages is None:
            pages = range(1, document.page_count + 1)
        _check_pages(document, pages)
        # Damaged PDFs can use one page object twice; it must only be turned once.
        indexes = {document.page_xref(number - 1): number - 1 for number in pages}
        for index in indexes.values():
            page = document[index]
            page.set_rotation((page.rotation + 90 * quarter_turns) % 360)
        return write_pdf(document, destination)


def arrange_pdf(source: Path, pages: Sequence[int], destination: Path) -> int:
    """Write exactly ``pages`` of ``source``, in this order, and return their number.

    Nothing of the pages left out stays in the file. A page can be used more than once.

    Raises:
        PageRangeError: If ``pages`` is empty or has pages that the PDF doesn't have.
        PdfValidationError: If the source can't be used or the result is too large.
    """
    with safe_pdf_errors(), open_pdf(source) as document:
        _check_pages(document, pages)
        check_page_limit(len(pages))
        keep_pages(document, pages)
        return write_pdf(document, destination)


def _check_pages(document: pymupdf.Document, pages: Sequence[int]) -> None:
    if not pages:
        raise PageRangeError("At least one page must be selected")
    if min(pages) < 1 or max(pages) > document.page_count:
        raise PageRangeError("Selected pages are not in the PDF")
