import pytest

from translate_pdf.shared.series.utils.series_title import (
    normalize_series_title,
    series_title_guesses,
)


def test_normalize_series_title_folds_width_case_and_separators() -> None:
    assert normalize_series_title("ONE_PIECE-01") == "one piece 01"
    assert normalize_series_title("ＯＮＥ　ＰＩＥＣＥ") == "one piece"
    assert normalize_series_title("  ワンピース!! ") == "ワンピース"


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("ONE_PIECE_01", ("one piece 01", "one piece")),
        ("[Group] One Piece v12 (JP)", ("group one piece v12 jp", "one piece")),
        ("ワンピース 第1201話", ("ワンピース 第1201話", "ワンピース")),
        ("원피스 1201화", ("원피스 1201화", "원피스")),
        ("One Piece", ("one piece",)),
        ("1", ()),
    ],
)
def test_series_title_guesses(name: str, expected: tuple[str, ...]) -> None:
    assert series_title_guesses(name) == expected
