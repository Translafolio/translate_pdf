import pymupdf
import pytest

from translate_pdf.ocr2pdf.model.text_glyph import TextGlyph
from translate_pdf.ocr2pdf.utils.inline_formulas import (
    find_inline_formulas,
    ink_box,
)

SIZE = 10.0


def _glyph(
    text: str,
    x: float,
    baseline: float,
    *,
    width: float = 5.0,
    size: float = SIZE,
    font: str = "Times-Roman",
    horizontal: bool = True,
    top: float | None = None,
    bottom: float | None = None,
) -> TextGlyph:
    return TextGlyph(
        text,
        font,
        size,
        (
            x,
            baseline - size * 0.8 if top is None else top,
            x + width,
            baseline + size * 0.2 if bottom is None else bottom,
        ),
        baseline,
        0,
        0,
        horizontal,
    )


def _page(
    *,
    lines: tuple[tuple[float, float, float], ...] = (),
    rectangles: tuple[tuple[float, float, float, float], ...] = (),
    thickness: float = 0.5,
) -> pymupdf.Page:
    document = pymupdf.open()
    page = document.new_page(width=300, height=300)
    for x0, x1, y in lines:
        page.draw_line((x0, y), (x1, y), width=thickness)
    for rectangle in rectangles:
        page.draw_rect(rectangle, color=None, fill=(0, 0, 0))
    return page


def _fraction_glyphs() -> list[TextGlyph]:
    # "12" over "34", under a rule that runs from x=50 to x=60 at y=100.
    return [
        _glyph("1", 50, 97),
        _glyph("2", 55, 97),
        _glyph("3", 50, 108),
        _glyph("4", 55, 108),
    ]


def test_a_rule_between_two_lines_of_text_makes_a_fraction() -> None:
    page = _page(lines=((50, 60, 100),))
    glyphs = [*_fraction_glyphs(), _glyph("x", 40, 100), _glyph("y", 62, 100)]

    formulas = find_inline_formulas(page, glyphs)

    assert len(formulas) == 1
    formula = formulas[0]
    assert formula.glyphs == frozenset({0, 1, 2, 3})
    assert formula.bbox[0] == 50 and formula.bbox[2] == 60
    assert formula.bbox[1] < 97 and formula.bbox[3] > 108
    # The sentence around it stands on the baseline of the nearest full-size text.
    assert formula.baseline == 100


def test_a_fraction_alone_stands_on_the_bottom_of_its_box() -> None:
    page = _page(lines=((50, 60, 100),))

    (formula,) = find_inline_formulas(page, _fraction_glyphs())

    assert formula.baseline == formula.bbox[3]


def test_thin_filled_rectangles_are_rules_too() -> None:
    page = _page(rectangles=((50, 99.75, 60, 100.25),))

    (formula,) = find_inline_formulas(page, _fraction_glyphs())

    assert formula.glyphs == frozenset({0, 1, 2, 3})


def test_curves_thick_bars_and_short_rules_are_not_rules() -> None:
    page = _page(rectangles=((50, 95, 60, 105), (50, 99.9, 50.5, 100.1)))
    page.draw_bezier((50, 100), (52, 90), (58, 110), (60, 100))

    assert find_inline_formulas(page, _fraction_glyphs()) == []


def test_a_rule_without_text_beside_it_is_ignored() -> None:
    page = _page(lines=((50, 60, 100),))

    assert find_inline_formulas(page, [_glyph("a", 200, 200)]) == []


def test_a_rule_much_longer_than_the_text_is_a_line_not_a_fraction() -> None:
    page = _page(lines=((50, 150, 100),))

    assert find_inline_formulas(page, _fraction_glyphs()) == []


def test_a_rule_needs_text_on_both_sides() -> None:
    page = _page(lines=((50, 60, 100),))

    assert find_inline_formulas(page, _fraction_glyphs()[:2]) == []
    assert find_inline_formulas(page, _fraction_glyphs()[2:]) == []


def test_text_that_goes_on_past_the_rule_is_underlined_not_a_fraction() -> None:
    page = _page(lines=((50, 60, 100),))
    glyphs = [*_fraction_glyphs(), _glyph("z", 61, 97)]

    assert find_inline_formulas(page, glyphs) == []


def test_text_below_the_rule_that_goes_on_is_not_a_fraction_either() -> None:
    page = _page(lines=((50, 60, 100),))
    glyphs = [*_fraction_glyphs(), _glyph("z", 61, 108)]

    assert find_inline_formulas(page, glyphs) == []


def test_a_full_size_letter_resting_on_the_rule_is_not_a_numerator() -> None:
    page = _page(lines=((50, 60, 100),))
    glyphs = [_glyph("1", 50, 99.5), _glyph("2", 55, 99.5), *_fraction_glyphs()[2:]]

    assert find_inline_formulas(page, glyphs) == []


def test_text_narrower_than_the_rule_is_not_a_fraction() -> None:
    page = _page(lines=((50, 65, 100),))
    glyphs = [
        _glyph("1", 50, 97),
        _glyph("3", 50, 108),
        _glyph("4", 55, 108),
    ]

    assert find_inline_formulas(page, glyphs) == []


def test_a_root_sign_takes_the_text_under_its_bar() -> None:
    page = _page(lines=((50, 70, 100),))
    glyphs = [
        _glyph("\u221a", 44, 100, top=92, bottom=112),
        _glyph("x", 52, 108),
        _glyph("2", 58, 108),
        _glyph("far", 200, 108),
    ]

    (formula,) = find_inline_formulas(page, glyphs)

    assert formula.glyphs == frozenset({0, 1, 2})


def test_a_root_sign_inside_the_bar_joins_a_fraction_under_it() -> None:
    page = _page(lines=((50, 60, 100),))
    glyphs = [
        _glyph("\u221a", 52, 101, width=3, top=92, bottom=112),
        _glyph("1", 50, 97),
        _glyph("2", 55, 97),
        _glyph("4", 55, 108),
    ]

    (formula,) = find_inline_formulas(page, glyphs)

    assert formula.glyphs == frozenset({0, 1, 2, 3})


def test_a_large_root_of_the_extension_font_hangs_from_a_rule() -> None:
    page = _page(lines=((50, 70, 100),))
    glyphs = [
        _glyph("r", 44, 100, font="CMEX10", top=92, bottom=112),
        _glyph("x", 52, 108),
    ]

    (formula,) = find_inline_formulas(page, glyphs)

    assert formula.glyphs == frozenset({0, 1})


def test_a_letter_that_looks_like_a_root_in_an_ordinary_font_is_not_one() -> None:
    page = _page(lines=((50, 70, 100),))
    glyphs = [_glyph("r", 44, 100), _glyph("x", 52, 108)]

    assert find_inline_formulas(page, glyphs) == []


def test_a_root_sign_far_from_the_rule_does_not_hang_from_it() -> None:
    page = _page(lines=((50, 70, 100),))
    glyphs = [_glyph("\u221a", 44, 130), _glyph("x", 52, 108)]

    assert find_inline_formulas(page, glyphs) == []


def test_vertical_and_blank_glyphs_are_never_formula_parts() -> None:
    page = _page(lines=((50, 60, 100),))
    glyphs = [
        _glyph("1", 50, 97, horizontal=False),
        _glyph("2", 55, 97, horizontal=False),
        _glyph(" ", 50, 108),
        _glyph(" ", 55, 108),
    ]

    assert find_inline_formulas(page, glyphs) == []


def test_a_large_symbol_of_the_extension_font_is_a_formula_by_itself() -> None:
    page = _page()
    glyphs = [
        _glyph("a", 10, 100),
        _glyph("\u2211", 20, 100, font="CMEX10", top=95, bottom=115),
        _glyph("b", 30, 100),
    ]

    (formula,) = find_inline_formulas(page, glyphs)

    assert formula.glyphs == frozenset({1})
    assert formula.baseline == 100


def test_a_wide_hat_of_the_extension_font_holds_the_letters_under_it() -> None:
    page = _page()
    glyphs = [
        _glyph("b", 20, 96, width=15, font="CMEX10"),
        _glyph("x", 22, 100),
        _glyph("y", 28, 100),
        _glyph("z", 60, 100),
    ]

    (formula,) = find_inline_formulas(page, glyphs)

    assert formula.glyphs == frozenset({0, 1, 2})


@pytest.mark.parametrize("accent", ["^", "\u00af", "~"])
def test_an_accent_over_a_variable_makes_a_formula(accent: str) -> None:
    page = _page()
    glyphs = [
        _glyph(accent, 20, 96, width=5),
        _glyph("x", 20, 100, font="CMMI10"),
        _glyph("n", 40, 100),
    ]

    (formula,) = find_inline_formulas(page, glyphs)

    assert formula.glyphs == frozenset({0, 1})


def test_an_accent_over_an_ordinary_letter_is_left_to_the_text() -> None:
    page = _page()
    glyphs = [_glyph("^", 20, 96), _glyph("x", 20, 100)]

    assert find_inline_formulas(page, glyphs) == []


def test_parts_that_share_a_glyph_become_one_formula() -> None:
    page = _page(lines=((50, 60, 100),))
    glyphs = [
        _glyph("1", 50, 97),
        _glyph("2", 55, 97),
        _glyph("(", 50, 108, width=10, font="CMEX10"),
    ]

    (formula,) = find_inline_formulas(page, glyphs)

    assert formula.glyphs == frozenset({0, 1, 2})


def test_unrelated_formulas_stay_apart() -> None:
    page = _page(lines=((50, 60, 100),))
    glyphs = [
        *_fraction_glyphs(),
        _glyph("\u2211", 150, 100, font="CMEX10", top=95, bottom=115),
    ]

    formulas = find_inline_formulas(page, glyphs)

    assert sorted(sorted(formula.glyphs) for formula in formulas) == [[0, 1, 2, 3], [4]]


def test_ink_box_trims_the_font_box_to_the_letters() -> None:
    glyph = _glyph("x", 10, 100, top=80, bottom=130)

    assert ink_box(glyph) == (10, 100 - SIZE * 0.72, 15, 100 + SIZE * 0.22)


def test_ink_box_never_inverts_a_box_that_lies_wholly_above_the_letters() -> None:
    glyph = _glyph("'", 10, 100, top=50, bottom=60)

    _, y0, _, y1 = ink_box(glyph)

    assert y1 >= y0


def test_ink_box_of_a_root_keeps_a_true_extent_that_starts_on_the_baseline() -> None:
    glyph = _glyph("\u221a", 10, 100, top=99, bottom=112)

    assert ink_box(glyph) == (10, 99, 15, 112)


def test_ink_box_of_a_root_reaching_above_the_baseline_hangs_from_it() -> None:
    glyph = _glyph("\u221a", 10, 100, top=85, bottom=112)

    assert ink_box(glyph) == (10, 99.5, 15, 100 + SIZE)


def test_ink_box_of_an_extension_symbol_but_not_of_its_accents() -> None:
    symbol = _glyph("(", 10, 100, font="CMEX10", top=85, bottom=112)
    accent = _glyph("b", 10, 100, font="CMEX10", top=85, bottom=112)

    assert ink_box(symbol) == (10, 99.5, 15, 110)
    assert ink_box(accent)[1] == 100 - SIZE * 0.72


def test_text_on_the_same_line_but_well_apart_does_not_cancel_a_fraction() -> None:
    page = _page(lines=((50, 60, 100),))
    glyphs = [*_fraction_glyphs(), _glyph("z", 65, 97)]

    (formula,) = find_inline_formulas(page, glyphs)

    assert formula.glyphs == frozenset({0, 1, 2, 3})
