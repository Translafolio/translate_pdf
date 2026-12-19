import pytest

from translate_pdf.ocr2pdf.model.text_region_kind import TextRegionKind
from translate_pdf.ocr2pdf.utils.text_region_kind import (
    layout_class_kind,
    parse_text_region_kind,
    serialize_text_region_kind,
)


def test_parse_text_region_kind_accepts_known_values_and_null() -> None:
    assert parse_text_region_kind(None) is None
    assert parse_text_region_kind("logo") is TextRegionKind.LOGO


@pytest.mark.parametrize(
    ("value", "error", "message"),
    [
        (3, TypeError, "string or null"),
        ("banner", ValueError, "Unknown OCR text region kind: banner"),
    ],
)
def test_parse_text_region_kind_rejects_invalid_values(
    value: object, error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        parse_text_region_kind(value)


def test_serialize_text_region_kind_only_emits_classified_regions() -> None:
    assert serialize_text_region_kind(None) == {}
    assert serialize_text_region_kind(TextRegionKind.SOUND_EFFECT) == {"kind": "sound_effect"}


def test_layout_class_kind_maps_known_engine_classes_only() -> None:
    assert layout_class_kind("section-header") is TextRegionKind.HEADING
    assert layout_class_kind("picture") is TextRegionKind.FIGURE
    assert layout_class_kind("something-new") is None
    assert layout_class_kind(None) is None
    assert layout_class_kind(5) is None
