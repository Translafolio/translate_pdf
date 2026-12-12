from ...ocr2pdf.model.metadata import TextMetadata
from ...ocr2pdf.model.text_region_kind import TextRegionKind
from ..model.constant import ARTWORK_LETTERING_KINDS


def keeps_source_lettering(
    span: TextMetadata, *, translate_artwork_lettering: bool
) -> bool:
    """Return whether a region stays untouched on the rendered page.

    Watermarks are not part of the work. Sound effects and title logos are
    drawn as artwork, so masking them usually damages the page more than it helps.
    """
    if span.kind is TextRegionKind.WATERMARK:
        return True
    return span.kind in ARTWORK_LETTERING_KINDS and not translate_artwork_lettering
