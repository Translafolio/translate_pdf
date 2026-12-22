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


def _linked_pdf(text: str, *, rotation: int = 0) -> bytes:
    """Write three pages that link to each other, with an outline and a field."""
    with pymupdf.open() as document:
        for number in range(3):
            page = document.new_page(width=300, height=500)
            page.insert_text((72, 72), f"{text} {number + 1}")
            page.set_rotation(rotation)
        for index, page in enumerate(document):
            page.insert_link(
                {
                    "kind": pymupdf.LINK_GOTO,
                    "from": pymupdf.Rect(20, 30, 60, 50),
                    "page": (index + 1) % 3,
                    "to": pymupdf.Point(0, 0),
                }
            )
        widget = pymupdf.Widget()
        widget.field_name = "name"
        widget.field_type = pymupdf.PDF_WIDGET_TYPE_TEXT
        widget.rect = pymupdf.Rect(100, 100, 200, 120)
        document[1].add_widget(widget)
        document.set_toc([[1, f"chapter {number}", number] for number in (1, 2, 3)])
        return document.tobytes()


def _links(document: pymupdf.Document) -> list[list[int]]:
    return [[link["page"] for link in page.get_links()] for page in document]


def test_replace_pages_keeps_links_outline_and_fields() -> None:
    result = replace_pages(_linked_pdf("old"), _linked_pdf("new"), [2])

    with pymupdf.open(stream=result.content, filetype="pdf") as document:
        assert ["new" in page.get_text() for page in document] == [False, True, False]
        assert _links(document) == [[1], [2], [0]]
        assert document.get_toc() == [[1, f"chapter {n}", n] for n in (1, 2, 3)]
        assert [widget.field_name for widget in document[1].widgets()] == ["name"]


@pytest.mark.parametrize("turned", ["base", "rendered"])
def test_replace_pages_moves_links_when_only_one_page_is_turned(turned: str) -> None:
    upright = _linked_pdf("page", rotation=90)
    with pymupdf.open(stream=upright, filetype="pdf") as document:
        document[1].remove_rotation()
        straight = document.tobytes()
        expected = document[1].get_links()[0]["from"]
        look = document[1].get_pixmap().samples
    base, rendered = (upright, straight) if turned == "base" else (straight, upright)

    result = replace_pages(base, rendered, [2])

    with pymupdf.open(stream=result.content, filetype="pdf") as document:
        page = document[1]
        assert page.rotation == 0
        assert (page.rect.width, page.rect.height) == (500, 300)
        assert page.get_pixmap().samples == look
        assert abs(page.get_links()[0]["from"] - expected) < 0.1
        assert _links(document) == [[1], [2], [0]]


def test_replace_pages_refuses_other_page_counts_and_missing_pages() -> None:
    base = _pdf("one", "two")

    with pytest.raises(ValueError, match="different number of pages"):
        replace_pages(base, _pdf("one"), [1])
    for page in (0, 3):
        with pytest.raises(ValueError, match=f"outside the PDF: {page}"):
            replace_pages(base, _pdf("a", "b"), [page])
