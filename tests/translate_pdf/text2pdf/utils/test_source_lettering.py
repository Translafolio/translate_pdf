import pytest

from translate_pdf.ocr2pdf.model.metadata import BoundingBox, TextMetadata
from translate_pdf.ocr2pdf.model.text_region_kind import TextRegionKind
from translate_pdf.text2pdf.utils.source_lettering import keeps_source_lettering


def _span(kind: TextRegionKind | None) -> TextMetadata:
    return TextMetadata("text", None, "10px", BoundingBox(0, 0, 10, 10), kind=kind)


@pytest.mark.parametrize(
    ("kind", "translate_artwork", "kept"),
    [
        (TextRegionKind.WATERMARK, True, True),
        (TextRegionKind.SOUND_EFFECT, False, True),
        (TextRegionKind.LOGO, False, True),
        (TextRegionKind.SOUND_EFFECT, True, False),
        (TextRegionKind.LOGO, True, False),
        (TextRegionKind.DIALOGUE, False, False),
        (None, False, False),
    ],
)
def test_keeps_source_lettering_for_watermarks_and_artwork(
    kind: TextRegionKind | None, translate_artwork: bool, kept: bool
) -> None:
    assert (
        keeps_source_lettering(_span(kind), translate_artwork_lettering=translate_artwork)
        is kept
    )
