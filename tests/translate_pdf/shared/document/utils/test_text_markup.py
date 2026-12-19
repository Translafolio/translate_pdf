from translate_pdf.shared.document.model.formula_mark import FormulaMark
from translate_pdf.shared.document.utils.text_markup import (
    FORMULA_MARK,
    formula_marks,
    plain_text,
    read_formula_mark,
    write_formula_mark,
)


def test_write_formula_mark_rounds_the_box_and_baseline() -> None:
    mark = FormulaMark((1.0, 2.456, 30.0, -4.0), 9.999, "x+1")

    assert write_formula_mark(mark) == (
        '<formula box="1.00,2.46,30.00,-4.00" baseline="10.00">x+1</formula>'
    )


def test_read_formula_mark_inverts_write_formula_mark() -> None:
    mark = FormulaMark((1.0, 2.0, 30.5, -4.0), 9.25, "a b")

    match = FORMULA_MARK.search(write_formula_mark(mark))

    assert match is not None
    assert read_formula_mark(match) == mark


def test_formula_marks_return_every_formula_in_reading_order() -> None:
    first = FormulaMark((0.0, 0.0, 1.0, 1.0), 1.0, "x")
    second = FormulaMark((2.0, 0.0, 3.0, 1.0), 1.0, "y")
    text = f"A {write_formula_mark(first)} and {write_formula_mark(second)}."

    assert formula_marks(text) == [first, second]
    assert formula_marks("no formulas") == []


def test_plain_text_drops_style_tags_and_keeps_formula_text() -> None:
    mark = write_formula_mark(FormulaMark((0.0, 0.0, 1.0, 1.0), 1.0, "x"))

    assert plain_text(f"a<sub>1</sub> <b>bold</b> {mark}!") == "a1 bold x!"
