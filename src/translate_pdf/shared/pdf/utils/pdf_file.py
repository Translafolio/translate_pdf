"""Open untrusted PDFs and write new ones without exposing native errors."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pymupdf

from ..model.constant import (
    MAX_PDF_PAGE_COUNT,
    MAX_PDF_SIZE_BYTES,
    MAX_PDF_SIZE_MIB,
    PDF_GARBAGE_LEVEL,
)
from ..model.pdf_validation_error import PdfValidationError
from .validation import validate_pdf


@contextmanager
def safe_pdf_errors() -> Iterator[None]:
    """Turn every error of the PDF library into one with a fixed reason."""
    try:
        yield
    except PdfValidationError:
        raise
    except (
        ArithmeticError,
        AttributeError,
        LookupError,
        RuntimeError,
        TypeError,
        ValueError,
        pymupdf.mupdf.FzErrorBase,
    ):
        # Damaged objects surface as many error types, and their messages can contain
        # document data; expose only a fixed reason.
        raise PdfValidationError("Input PDF could not be processed safely") from None


@contextmanager
def open_pdf(input_path: Path) -> Iterator[pymupdf.Document]:
    """Open a PDF that has pages, needs no password and is within the limits."""
    if input_path.stat().st_size > MAX_PDF_SIZE_BYTES:
        raise PdfValidationError(
            f"Input PDF exceeds the {MAX_PDF_SIZE_MIB} MiB size limit"
        )
    with pymupdf.open(input_path) as document:
        if not document.is_pdf:
            raise PdfValidationError("Input file is not a PDF document")
        if document.needs_pass:
            raise PdfValidationError("Password-protected PDFs are not supported")
        if document.page_count < 1:
            raise PdfValidationError("Input PDF must contain at least one page")
        if document.page_count > MAX_PDF_PAGE_COUNT:
            raise PdfValidationError(
                f"Input PDF exceeds the {MAX_PDF_PAGE_COUNT} page limit"
            )
        yield document


def check_page_limit(page_count: int) -> None:
    if page_count > MAX_PDF_PAGE_COUNT:
        raise PdfValidationError(
            f"The new PDF would exceed the {MAX_PDF_PAGE_COUNT} page limit"
        )


def write_pdf(
    document: pymupdf.Document,
    destination: Path,
    *,
    garbage: int = PDF_GARBAGE_LEVEL,
    keeps_id: bool = False,
) -> int:
    """Save ``document`` as a valid PDF and return its page count.

    With ``keeps_id`` the file stays the same document to other programs. Its new
    identifier would be random, and so would be its size, by a few bytes.
    ``destination`` only appears when it is complete and valid.
    """
    unfinished = destination.with_name(f".{destination.stem}.part.pdf")
    try:
        document.save(
            unfinished,
            garbage=garbage,
            deflate=True,
            use_objstms=1,
            no_new_id=keeps_id,
        )
        if unfinished.stat().st_size > MAX_PDF_SIZE_BYTES:
            raise PdfValidationError(
                f"The new PDF exceeds the {MAX_PDF_SIZE_MIB} MiB size limit"
            )
        page_count = validate_pdf(unfinished)
        unfinished.replace(destination)
    finally:
        unfinished.unlink(missing_ok=True)
    return page_count
