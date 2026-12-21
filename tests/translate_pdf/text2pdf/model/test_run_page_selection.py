from translate_pdf.text2pdf.model.run_page_selection import RunPageSelection


def test_every_page_keeps_its_number() -> None:
    pages = RunPageSelection(None)

    assert pages.source_page(4) == 4
    assert pages.step_page(4) == 4


def test_selected_pages_map_both_ways() -> None:
    pages = RunPageSelection((2, 5, 9))

    assert [pages.source_page(page) for page in (1, 2, 3)] == [2, 5, 9]
    assert [pages.step_page(page) for page in (2, 5, 9)] == [1, 2, 3]
    assert pages.step_page(3) is None
