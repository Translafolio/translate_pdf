import pytest

from translate_pdf.ocr2pdf.model.metadata import BoundingBox, TextMetadata
from translate_pdf.ocr2pdf.model.suspicious_read_reason import SuspiciousReadReason
from translate_pdf.ocr2pdf.model.text_region_kind import TextRegionKind
from translate_pdf.ocr2pdf.utils.suspicious_reads import (
    contains_name,
    find_read_issue,
    is_expected_script_reading,
)


def _span(
    text: str,
    kind: TextRegionKind | None = TextRegionKind.DIALOGUE,
    *,
    font_size: str = "20px",
    box: BoundingBox | None = None,
) -> TextMetadata:
    return TextMetadata(text, None, font_size, box or BoundingBox(0, 0, 40, 100), kind)


@pytest.mark.parametrize(
    ("span", "reason"),
    [
        (_span("ドドド", TextRegionKind.SOUND_EFFECT), None),
        (_span("  "), SuspiciousReadReason.EMPTY),
        (_span("あ�い"), SuspiciousReadReason.INVALID_CHARACTERS),
        (_span("あ\x07い"), SuspiciousReadReason.INVALID_CHARACTERS),
        (_span("あい"), SuspiciousReadReason.INVALID_CHARACTERS),
        (_span("www.shonenjump.com", TextRegionKind.SIGN), None),
        (_span("Hello there"), SuspiciousReadReason.UNEXPECTED_SCRIPT),
        (_span("OK!"), None),
        (_span("あ", box=BoundingBox(0, 0, 200, 300)), SuspiciousReadReason.PARTIAL_READ),
        (_span("こんな場所で\n生きて"), None),
        (_span("あ", font_size="large", box=BoundingBox(0, 0, 200, 300)), None),
        (_span("あ", font_size="0px", box=BoundingBox(0, 0, 200, 300)), None),
        (_span("あ", box=BoundingBox(0, 0, 0, 300)), None),
    ],
)
def test_find_read_issue(span: TextMetadata, reason: SuspiciousReadReason | None) -> None:
    assert find_read_issue(span, "jpn") is reason


def test_unknown_languages_expect_latin() -> None:
    assert find_read_issue(_span("Hello there"), "xyz") is None


def test_contains_name_checks_only_sound_effects() -> None:
    names = ["エルバフ", " "]

    assert contains_name(_span("エル バフ!!", TextRegionKind.SOUND_EFFECT), names)
    assert not contains_name(_span("シュルッ!", TextRegionKind.SOUND_EFFECT), names)
    assert not contains_name(_span("エルバフ!!"), names)


@pytest.mark.parametrize(
    ("text", "expected"),
    [("802N", False), ("!!", False), ("シュルッ!", True), ("ガ", True), ("ZZZ", False)],
)
def test_is_expected_script_reading(text: str, expected: bool) -> None:
    assert is_expected_script_reading(text, "jpn") is expected
