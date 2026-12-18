import pymupdf

from translate_pdf.text2pdf.utils.document_formulas import copy_places, restore_places


def _page_with_square(rect: pymupdf.Rect) -> pymupdf.Page:
    page = pymupdf.open().new_page(width=200, height=200)
    page.draw_rect(rect, fill=(1, 0, 0), color=None)
    return page


def _is_red(page: pymupdf.Page, x: float, y: float) -> bool:
    pixmap = page.get_pixmap(clip=pymupdf.Rect(x, y, x + 1, y + 1), alpha=False)
    red, green, blue = pixmap.samples[:3]
    return red > 200 and green < 60 and blue < 60


def test_no_places_make_no_document() -> None:
    page = _page_with_square(pymupdf.Rect(20, 20, 40, 40))

    assert copy_places(page.get_displaylist(annots=0), []) is None


def test_each_place_becomes_a_page_of_its_own_size_holding_what_was_drawn_there() -> None:
    page = _page_with_square(pymupdf.Rect(20, 20, 40, 40))
    places = [(10.0, 10.0, 50.0, 50.0), (100.0, 100.0, 130.0, 120.0)]

    with copy_places(page.get_displaylist(annots=0), places) as copies:
        assert copies is not None
        assert copies.page_count == 2
        assert copies[0].rect == pymupdf.Rect(0, 0, 40, 40)
        assert copies[1].rect == pymupdf.Rect(0, 0, 30, 20)
        assert _is_red(copies[0], 20, 20)
        assert not _is_red(copies[1], 15, 10)


def test_a_place_is_drawn_again_after_it_was_erased() -> None:
    page = _page_with_square(pymupdf.Rect(20, 20, 40, 40))
    drawn = page.get_displaylist(annots=0)
    page.draw_rect(pymupdf.Rect(0, 0, 200, 200), fill=(1, 1, 1), color=None)
    assert not _is_red(page, 30, 30)

    restore_places(page, drawn, [(20.0, 20.0, 40.0, 40.0)])

    assert _is_red(page, 30, 30)
    # Only the place comes back, not what is around it.
    assert not _is_red(page, 100, 100)


def test_restoring_no_places_changes_nothing() -> None:
    page = _page_with_square(pymupdf.Rect(20, 20, 40, 40))
    drawn = page.get_displaylist(annots=0)
    page.draw_rect(pymupdf.Rect(0, 0, 200, 200), fill=(1, 1, 1), color=None)

    restore_places(page, drawn, [])

    assert not _is_red(page, 30, 30)
