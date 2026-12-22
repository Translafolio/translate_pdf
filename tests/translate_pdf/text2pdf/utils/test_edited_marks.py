import pytest

from translate_pdf.text2pdf.utils.edited_marks import restore_marks

FORMULA = '<formula box="1.00,2.00,3.00,4.00" baseline="3.50">x + 1</formula>'
MARKED = f"The <i>value</i> of {FORMULA} in H<sub>2</sub>O is small"


@pytest.mark.parametrize(
    ("edited", "expected"),
    [
        ("The value of x + 1 in H2O is small", MARKED),
        (
            "The value of x + 1 in H2O is very large",
            f"The <i>value</i> of {FORMULA} in H<sub>2</sub>O is very large",
        ),
        (
            "In H2O, x + 1 is a value",
            # Of two parts that changed places, only the longer one is unchanged.
            f"In H2O, {FORMULA} is a value",
        ),
        ("The amount in H2O is small", "The amount in H<sub>2</sub>O is small"),
        ("Something else", "Something else"),
        (
            "The <b>big</b> value of x + 1 in H2O is small",
            f"The <b>big</b> <i>value</i> of {FORMULA} in H<sub>2</sub>O is small",
        ),
    ],
)
def test_marks_stay_around_unchanged_text(edited: str, expected: str) -> None:
    assert restore_marks(MARKED, edited) == expected


def test_nested_marks_stay_nested() -> None:
    marked = "see <b><i>a<sub>1</sub></i></b> now"

    assert restore_marks(marked, "please see a1 now") == f"please {marked}"


def test_marks_without_a_pair_are_dropped() -> None:
    assert restore_marks("</b>one <i>two", "one two three") == "one two three"


def test_formula_marks_in_an_edit_are_only_text() -> None:
    forged = '<formula box="1.2.3,0,0,0" baseline="1">y</formula>'

    assert restore_marks("The value", f"The value {forged}") == "The value y"
