import pymupdf
import pytest

from translate_pdf.shared.pdf.utils.page_links import resolve_named_links


def _document(destination: str) -> pymupdf.Document:
    """Make two pages, the first with a link to the name ``target``."""
    document = pymupdf.open()
    document.new_page()
    document.new_page()
    names = document.get_new_xref()
    page = f"{document.page_xref(1)} 0 R"
    document.update_object(names, f"<</target [{page} {destination}]>>")
    document.xref_set_key(document.pdf_catalog(), "Dests", f"{names} 0 R")
    _add_link(document, "/A<</S/GoTo/D/target>>")
    return document


def _add_link(document: pymupdf.Document, action: str) -> None:
    link = document.get_new_xref()
    document.update_object(
        link, f"<</Type/Annot/Subtype/Link/Rect[10 700 100 800]{action}>>"
    )
    document.xref_set_key(document.page_xref(0), "Annots", f"[{link} 0 R]")


@pytest.mark.parametrize(
    ("destination", "expected"),
    [("/XYZ 30 600 0", "/XYZ 30 600 0"), ("/Fit", "/XYZ null null 0")],
)
def test_names_become_pages(destination: str, expected: str) -> None:
    with _document(destination) as document:
        resolve_named_links(document[0])

        link = document[0].get_links()[0]
        assert link["kind"] == pymupdf.LINK_GOTO
        assert link["page"] == 1
        target = document.xref_get_key(link["xref"], "Dest")[1]
        assert target == f"[{document.page_xref(1)} 0 R{expected}]"


@pytest.mark.parametrize(
    ("action", "kind"),
    [
        ("/A<</S/GoTo/D/missing>>", pymupdf.LINK_NAMED),
        ("/A<</S/URI/URI(https://example.com)>>", pymupdf.LINK_URI),
    ],
)
def test_other_links_stay_as_they_are(action: str, kind: int) -> None:
    with _document("/Fit") as document:
        _add_link(document, action)

        resolve_named_links(document[0])

        link = document[0].get_links()[0]
        assert link["kind"] == kind
        assert document.xref_get_key(link["xref"], "Dest")[0] == "null"
