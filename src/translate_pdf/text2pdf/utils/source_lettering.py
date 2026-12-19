from ...ocr2pdf.model.constant import UNTRANSLATED_REGION_KINDS
from ...ocr2pdf.model.metadata import TextMetadata
from ...ocr2pdf.model.text_region_kind import TextRegionKind
from ..model.constant import ARTWORK_LETTERING_KINDS


def keeps_source_lettering(
    span: TextMetadata, *, translate_artwork_lettering: bool
) -> bool:
    """Return whether a region stays untouched on the rendered page.

    Watermarks are not part of the work. Sound effects, title logos and the labels
    of figures are drawn as artwork, so masking them usually damages the page more
    than it helps. Formulas, code and references are never translated.
    """
    if span.kind is TextRegionKind.WATERMARK or span.kind in UNTRANSLATED_REGION_KINDS:
        return True
    return span.kind in ARTWORK_LETTERING_KINDS and not translate_artwork_lettering
