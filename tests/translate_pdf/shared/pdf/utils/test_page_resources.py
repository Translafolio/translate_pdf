import pymupdf
import pytest

from translate_pdf.shared.pdf.utils.page_resources import (
    drop_unused_resources,
    own_dictionary,
)


def _object(document: pymupdf.Document, value: str, stream: bytes | None = None) -> int:
    xref: int = document.get_new_xref()
    document.update_object(xref, value)
    if stream is not None:
        document.update_stream(xref, stream)
    return xref


def _form(document: pymupdf.Document, stream: bytes, resources: str = "") -> int:
    return _object(
        document,
        f"<</Type/XObject/Subtype/Form/BBox[0 0 9 9]{resources}>>",
        stream,
    )


def _page(document: pymupdf.Document, content: bytes, resources: str) -> int:
    """Add a page and return its object, which stays valid when more are added."""
    xref: int = document.new_page().xref
    contents = _object(document, "<<>>", content)
    document.xref_set_key(xref, "Contents", f"{contents} 0 R")
    document.xref_set_key(xref, "Resources", resources)
    return xref


def _names(document: pymupdf.Document, xref: int, key: str) -> list[str]:
    copy = own_dictionary(document, xref, key)
    assert copy is not None
    return sorted(document.xref_get_keys(copy))


def test_pages_that_share_a_list_keep_only_what_each_uses() -> None:
    with pymupdf.open() as document:
        picture = _object(document, "<</Subtype/Image>>", b"x")
        shared = _object(
            document,
            f"<</XObject<</A {picture} 0 R/B {picture} 0 R/C#20D {picture} 0 R>>"
            "/ColorSpace<</DefaultRGB/DeviceRGB>>>>",
        )
        first = _page(document, b"/A Do", f"{shared} 0 R")
        second = _page(document, b"/B Do /C#20D Do", f"{shared} 0 R")

        drop_unused_resources(document)

        assert _names(document, first, "Resources/XObject") == ["A"]
        assert _names(document, second, "Resources/XObject") == ["B", "C D"]
        assert _names(document, first, "Resources/ColorSpace") == ["DefaultRGB"]
        assert document[0].read_contents() == b"/A Do"


def test_nested_drawings_keep_what_they_use() -> None:
    with pymupdf.open() as document:
        picture = _object(document, "<</Subtype/Image>>", b"x")
        own = _form(
            document,
            b"/A Do",
            f"/Resources<</XObject<</A {picture} 0 R/B {picture} 0 R>>>>",
        )
        # Without a list of its own, a drawing uses that of the page.
        borrowing = _form(document, b"/C Do /Borrowing Do")
        resources = (
            f"<</XObject<</Own {own} 0 R/Borrowing {borrowing} 0 R/A {picture} 0 R"
            f"/C {picture} 0 R>>>>"
        )
        page = _page(document, b"/Own Do /Borrowing Do", resources)
        _page(document, b"/Own Do", resources)

        drop_unused_resources(document)

        assert _names(document, page, "Resources/XObject") == [
            "Borrowing",
            "C",
            "Own",
        ]
        assert _names(document, own, "Resources/XObject") == ["A"]


def test_a_list_with_a_name_that_cannot_be_looked_up_stays() -> None:
    with pymupdf.open() as document:
        picture = _object(document, "<</Subtype/Image>>", b"x")
        page = _page(
            document,
            b"/A#2FB Do",
            f"<</XObject<</A#2FB {picture} 0 R/C {picture} 0 R>>>>",
        )

        drop_unused_resources(document)

        assert _names(document, page, "Resources/XObject") == ["A/B", "C"]


@pytest.mark.parametrize("resources", ["null", "<<>>"])
def test_pages_without_resources_are_left_alone(resources: str) -> None:
    with pymupdf.open() as document:
        _page(document, b"0 0 9 9 re f", resources)

        drop_unused_resources(document)

        assert document[0].read_contents() == b"0 0 9 9 re f"
