from collections.abc import Callable

import pytest

from translate_pdf.sdk.v1 import TextEdit

# Values of the wrong type, as an untyped caller could pass them.
_UNCHECKED: Callable[..., object] = TextEdit


def test_text_edit_keeps_line_breaks() -> None:
    edit = TextEdit(1, 0, "Hello", "Hola\nmundo")

    assert (edit.page, edit.index, edit.translation) == (1, 0, "Hola\nmundo")


@pytest.mark.parametrize(
    ("values", "error", "message"),
    [
        ((True, 0, "a", "b"), TypeError, "page must be an integer"),
        (("1", 0, "a", "b"), TypeError, "page must be an integer"),
        ((1, False, "a", "b"), TypeError, "index must be an integer"),
        ((1, 0.0, "a", "b"), TypeError, "index must be an integer"),
        ((0, 0, "a", "b"), ValueError, "page must be at least 1"),
        ((1, -1, "a", "b"), ValueError, "index must not be negative"),
        ((1, 0, None, "b"), TypeError, "source_text must be a string"),
        ((1, 0, "a", None), TypeError, "translation must be a string"),
        ((1, 0, "a", " \n"), ValueError, "translation must not be blank"),
        ((1, 0, "a", "b" * 20_001), ValueError, "at most 20000 characters"),
    ],
)
def test_text_edit_refuses_invalid_values(
    values: tuple[object, object, object, object], error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        _UNCHECKED(*values)
