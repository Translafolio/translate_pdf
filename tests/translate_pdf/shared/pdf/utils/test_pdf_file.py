from pathlib import Path
from traceback import format_exception

import pymupdf
import pytest

from translate_pdf.shared.pdf.model.pdf_validation_error import PdfValidationError
from translate_pdf.shared.pdf.utils import pdf_file
from translate_pdf.shared.pdf.utils.pdf_file import (
    check_page_limit,
    open_pdf,
    safe_pdf_errors,
    write_pdf,
)

SENSITIVE_DETAIL = "private text from the document"


@pytest.mark.parametrize(
    "native_error",
    [
        pymupdf.mupdf.FzErrorFormat(SENSITIVE_DETAIL),
        RuntimeError(SENSITIVE_DETAIL),
        ValueError(SENSITIVE_DETAIL),
        KeyError(SENSITIVE_DETAIL),
        TypeError(SENSITIVE_DETAIL),
    ],
    ids=["mupdf", "runtime", "value", "key", "type"],
)
def test_native_errors_do_not_expose_document_data(native_error: Exception) -> None:
    with pytest.raises(PdfValidationError) as error, safe_pdf_errors():
        raise native_error

    assert str(error.value) == "Input PDF could not be processed safely"
    assert SENSITIVE_DETAIL not in "".join(format_exception(error.value))


def test_validation_errors_keep_their_reason() -> None:
    with pytest.raises(PdfValidationError, match="^reason$"), safe_pdf_errors():
        raise PdfValidationError("reason")


def test_opens_a_pdf(tmp_path: Path, pdf_content: bytes) -> None:
    source = tmp_path / "source.pdf"
    source.write_bytes(pdf_content)

    with open_pdf(source) as document:
        assert document.page_count == 1


def test_refuses_a_password_protected_pdf(tmp_path: Path) -> None:
    source = tmp_path / "locked.pdf"
    with pymupdf.open() as document:
        document.new_page()
        document.save(
            source, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="a", owner_pw="b"
        )

    with pytest.raises(PdfValidationError, match="^Password-protected"), open_pdf(source):
        pass


def test_refuses_another_kind_of_document(tmp_path: Path) -> None:
    source = tmp_path / "source.txt"
    source.write_text("plain text")

    with pytest.raises(PdfValidationError, match="^Input file is not a PDF"), open_pdf(source):
        pass


@pytest.mark.parametrize(
    ("limit", "message"),
    [("MAX_PDF_SIZE_BYTES", "size limit$"), ("MAX_PDF_PAGE_COUNT", "page limit$")],
)
def test_refuses_a_pdf_over_the_limits(
    tmp_path: Path,
    pdf_content: bytes,
    monkeypatch: pytest.MonkeyPatch,
    limit: str,
    message: str,
) -> None:
    source = tmp_path / "source.pdf"
    source.write_bytes(pdf_content)
    monkeypatch.setattr(pdf_file, limit, 0)

    with pytest.raises(PdfValidationError, match=message), open_pdf(source):
        pass


def test_refuses_a_pdf_without_pages(tmp_path: Path, pdf_content: bytes) -> None:
    source = tmp_path / "empty.pdf"
    source.write_bytes(pdf_content.replace(b"/Count 1", b"/Count 0"))

    with pytest.raises(PdfValidationError, match="at least one page$"), open_pdf(source):
        pass


def test_limits_the_page_count() -> None:
    check_page_limit(1500)
    with pytest.raises(PdfValidationError, match="exceed the 1500 page limit$"):
        check_page_limit(1501)


def test_writes_a_pdf_and_nothing_else(tmp_path: Path) -> None:
    destination = tmp_path / "new.pdf"
    with pymupdf.open() as document:
        document.new_page()
        document.new_page()
        assert write_pdf(document, destination) == 2

    assert list(tmp_path.iterdir()) == [destination]


def test_a_pdf_that_is_too_large_is_not_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pdf_file, "MAX_PDF_SIZE_BYTES", 10)
    with pymupdf.open() as document:
        document.new_page()
        with pytest.raises(PdfValidationError, match="exceeds the 200 MiB size limit$"):
            write_pdf(document, tmp_path / "new.pdf")

    assert not list(tmp_path.iterdir())
