import pymupdf

from translate_pdf.shared.pdf.utils.pdf_merging import append_pdf


def _document(*texts: str) -> pymupdf.Document:
    document = pymupdf.open()
    for text in texts:
        document.new_page().insert_text((72, 72), text)
    return document


def _layered(*, visible: bool) -> pymupdf.Document:
    document = pymupdf.open()
    layer = document.add_ocg(f"layer {visible}", on=visible)
    document.new_page().draw_rect((0, 0, 100, 100), fill=(1, 0, 0), oc=layer)
    # Reading the layer state needs a saved document.
    return pymupdf.open("pdf", document.tobytes())


def test_outline_and_links_move_with_the_pages() -> None:
    source = _document("a", "b")
    source[0].insert_link(
        {
            "kind": pymupdf.LINK_GOTO,
            "from": pymupdf.Rect(0, 0, 50, 50),
            "page": 1,
            "to": pymupdf.Point(0, 100),
        }
    )
    target = {"kind": pymupdf.LINK_GOTO, "page": 1, "to": pymupdf.Point(0, 300)}
    source.set_toc([[1, "first", 1], [2, "second", 2, target]])

    with _document("x", "y", "z") as merged, source:
        outline = append_pdf(merged, source)
        merged.set_toc(outline)

        assert [page.get_text().strip() for page in merged] == ["x", "y", "z", "a", "b"]
        assert merged.get_toc() == [[1, "first", 4], [2, "second", 5]]
        assert merged.get_toc(simple=False)[1][3]["to"].y == 300
        assert merged[3].get_links()[0]["page"] == 4


def test_outline_entries_without_a_page_stay_in_place() -> None:
    web = {"kind": pymupdf.LINK_URI, "uri": "https://example.com"}
    with _document("a", "b") as source, _document("x") as merged:
        source.set_toc([[1, "web", -1, web], [1, "named", 1], [1, "whole", 1], [1, "gone", 1]])
        named, whole, gone = source.get_outline_xrefs()[1:]
        names = source.get_new_xref()
        page = f"{source.page_xref(1)} 0 R"
        source.update_object(
            names, f"<</point [{page} /XYZ 0 700 0]/page [{page} /Fit]>>"
        )
        source.xref_set_key(source.pdf_catalog(), "Dests", f"{names} 0 R")
        for xref, name in ((named, "point"), (whole, "page"), (gone, "missing")):
            source.xref_set_key(xref, "A", "null")
            source.xref_set_key(xref, "Dest", f"/{name}")
        saved = pymupdf.open("pdf", source.tobytes())

        merged.set_toc(append_pdf(merged, saved))

        entries = merged.get_toc(simple=False)
        assert [entry[:3] for entry in entries] == [
            [1, "web", -1],
            [1, "named", 3],
            [1, "whole", 3],
            [1, "gone", -1],
        ]
        assert entries[0][3]["uri"] == "https://example.com"
        # 700 points above the bottom of a page of 842 points.
        assert entries[1][3]["to"].y == 142
        assert entries[2][3]["to"].y == 0


def test_hidden_layers_stay_hidden() -> None:
    with pymupdf.open() as merged:
        for visible in (False, True, False):
            with _layered(visible=visible) as source:
                append_pdf(merged, source)
        with pymupdf.open("pdf", merged.tobytes()) as saved:
            colors = [page.get_pixmap().pixel(50, 50) for page in saved]

    assert colors == [(255, 255, 255), (255, 0, 0), (255, 255, 255)]
