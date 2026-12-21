import pymupdf
import pytest

from translate_pdf.text2pdf.utils.page_replacement import replace_pages


def _pdf(*texts: str) -> bytes:
    with pymupdf.open() as document:
        for text in texts:
            document.new_page().insert_text((72, 72), text)
        return document.tobytes()


def _texts(content: bytes) -> list[str]:
    with pymupdf.open(stream=content, filetype="pdf") as document:
        return [page.get_text().strip() for page in document]


def test_replace_pages_takes_only_the_given_pages() -> None:
    base = _pdf("old one", "old two", "old three")
    rendered = _pdf("new one", "new two", "new three")

    result = replace_pages(base, rendered, [3, 1, 3])

    assert _texts(result.content) == ["new one", "old two", "new three"]
    assert result.page_count == 3


def test_replace_pages_refuses_other_page_counts_and_missing_pages() -> None:
    base = _pdf("one", "two")

    with pytest.raises(ValueError, match="different number of pages"):
        replace_pages(base, _pdf("one"), [1])
    for page in (0, 3):
        with pytest.raises(ValueError, match=f"outside the PDF: {page}"):
            replace_pages(base, _pdf("a", "b"), [page])
