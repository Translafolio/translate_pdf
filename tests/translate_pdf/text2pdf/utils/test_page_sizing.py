from translate_pdf.text2pdf.model.sized_lettering import SizedLettering
from translate_pdf.text2pdf.utils.page_sizing import page_text_sizes


def _items(*pairs: tuple[float, float]) -> list[SizedLettering]:
    return [SizedLettering(source, fitted) for source, fitted in pairs]


def test_a_page_without_text_has_no_sizes() -> None:
    assert page_text_sizes([]) == []


def test_ordinary_text_shares_a_size_taken_low_among_the_sizes_that_fit() -> None:
    sizes = page_text_sizes(_items((10, 20), (10, 10), (10, 14), (10, 16)))

    # The shared size is 14; no text shrinks below three quarters of what fits it.
    assert sizes == [15, 14, 14, 14]


def test_a_shout_keeps_its_proportion_to_the_rest() -> None:
    sizes = page_text_sizes(_items((10, 12), (10, 12), (10, 12), (20, 18)))

    assert sizes == [12, 12, 12, 24]


def test_smaller_lettering_keeps_the_size_that_fits_it() -> None:
    sizes = page_text_sizes(_items((10, 12), (10, 12), (10, 12), (5, 7)))

    assert sizes == [12, 12, 12, 7]


def test_text_near_the_usual_source_size_is_not_a_separate_tier() -> None:
    sizes = page_text_sizes(_items((10, 12), (12, 12), (9, 12)))

    assert sizes == [12, 12, 12]
