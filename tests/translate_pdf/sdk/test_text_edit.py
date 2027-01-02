from collections.abc import Callable

import pytest

from translate_pdf.sdk.v1 import TextEdit

# Values of the wrong type, as an untyped caller could pass them.
_UNCHECKED: Callable[..., object] = TextEdit


def test_text_edit_keeps_line_breaks() -> None:
    edit = TextEdit(1, 0, "Hello", "Hola\nmundo")

    assert (edit.page, edit.index, edit.translation) == (1, 0, "Hola\nmundo")


def test_text_edit_accepts_a_new_box_with_explicit_styling() -> None:
    edit = TextEdit(
        1,
        None,
        "",
        "Hola",
        bbox=(0, 0, 100, 30),
        background_enabled=True,
        background_color="#aBcDef",
        background_opacity=0,
        text_opacity=1,
        font_size=512,
        show_original=False,
    )

    assert edit.bbox == (0, 0, 100, 30)
    assert edit.index is None
    assert edit.background_enabled
    assert edit.background_color == "#aBcDef"
    assert (edit.background_opacity, edit.text_opacity, edit.font_size) == (0, 1, 512)
    assert edit.show_original is False


@pytest.mark.parametrize(
    ("source", "bbox"),
    [("", None), ("source", (1, 2, 3, 4))],
)
def test_new_box_requires_bounds_and_empty_source(
    source: str, bbox: tuple[float, float, float, float] | None
) -> None:
    with pytest.raises(ValueError, match="require a bbox and empty source_text"):
        TextEdit(1, None, source, "Hola", bbox=bbox)


@pytest.mark.parametrize(
    "bbox",
    [(float("inf"), 0, 5, 5), (0, -1, 5, 5), (0, 0, 0, 5)],
)
def test_text_edit_refuses_invalid_bounds(bbox: tuple[float, float, float, float]) -> None:
    with pytest.raises(ValueError, match="Invalid text box dimensions"):
        TextEdit(1, 0, "Hello", "Hola", bbox=bbox)


@pytest.mark.parametrize(
    ("style", "error", "message"),
    [
        ({"background_color": "white"}, ValueError, "must be #RRGGBB"),
        ({"background_opacity": -0.1}, ValueError, "must be between zero and one"),
        ({"text_opacity": 1.1}, ValueError, "must be between zero and one"),
        ({"font_size": True}, ValueError, "must be between 1 and 512 points"),
        ({"font_size": 0.9}, ValueError, "must be between 1 and 512 points"),
        ({"show_original": "yes"}, TypeError, "show_original must be a boolean"),
    ],
)
def test_text_edit_refuses_invalid_styling(
    style: dict[str, object], error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        _UNCHECKED(1, 0, "Hello", "Hola", **style)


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
