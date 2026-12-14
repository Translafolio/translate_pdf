from pathlib import Path

import pymupdf
import pytest

from translate_pdf.shared.pdf.model.pdf_validation_error import PdfValidationError
from translate_pdf.shared.pdf.utils.page_selection import select_pdf_pages


def _source(path: Path, pages: int = 4) -> Path:
    document = pymupdf.open()
    for number in range(1, pages + 1):
        document.new_page().insert_text((72, 72), f"page {number}")
    document.set_metadata({"title": "One Piece"})
    document.save(path)
    document.close()
    return path


def test_select_pdf_pages_keeps_page_order_name_and_metadata(tmp_path: Path) -> None:
    source = _source(tmp_path / "ONE_PIECE.pdf")

    selected = select_pdf_pages(source, (3, 1, 3), tmp_path / "selected")

    assert selected == tmp_path / "selected" / "ONE_PIECE.pdf"
    with pymupdf.open(selected) as document:
        assert [page.get_text().strip() for page in document] == ["page 1", "page 3"]
        assert document.metadata is not None
        assert document.metadata["title"] == "One Piece"


def test_select_pdf_pages_is_reproducible(tmp_path: Path) -> None:
    source = _source(tmp_path / "source.pdf")

    first = select_pdf_pages(source, (2,), tmp_path / "a").read_bytes()
    second = select_pdf_pages(source, (2,), tmp_path / "b").read_bytes()

    assert first == second


def test_select_pdf_pages_rejects_missing_pages(tmp_path: Path) -> None:
    source = _source(tmp_path / "source.pdf", pages=2)

    with pytest.raises(PdfValidationError, match="has 2 pages: 0, 5"):
        select_pdf_pages(source, (0, 1, 5), tmp_path / "selected")
