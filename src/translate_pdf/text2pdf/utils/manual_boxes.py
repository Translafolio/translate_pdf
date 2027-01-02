"""Draw user placements separately so automatic layout cannot move or cover them."""

from dataclasses import replace

import pymupdf

from ...ocr2pdf.model.metadata import BoundingBox, PageMetadata
from ...translate.model.metadata import TranslatedPageMetadata
from ..model.manual_box import ManualBox
from .document_story import styled_lines
from .lettering_inpaint import inpaint_scanned_lettering, is_scanned_page
from .subset_story import SubsetStory


def _rect(bounds: BoundingBox) -> pymupdf.Rect:
    return pymupdf.Rect(
        bounds.x, bounds.y, bounds.x + bounds.width, bounds.y + bounds.height
    )


def reserve_boxes(
    page: pymupdf.Page,
    source: PageMetadata,
    translated: TranslatedPageMetadata,
    boxes: list[ManualBox],
) -> tuple[PageMetadata, TranslatedPageMetadata]:
    """Remove original glyphs without whitening the underlying artwork."""
    replaced = {box.index for box in boxes if box.index is not None}
    if not replaced:
        return source, translated
    # Both kinds of placement leave automatic layout. Only replacements
    # should erase the source glyphs or inpaint the underlying scan.
    regions = [
        source.text[box.index].bounding_box
        for box in boxes
        if box.index is not None and not box.show_original
    ]
    scanned = is_scanned_page(page)
    if regions and (not scanned or page.get_texttrace()):
        for region in regions:
            page.add_redact_annot(_rect(region), fill=(), cross_out=False)
        page.apply_redactions(
            images=pymupdf.PDF_REDACT_IMAGE_NONE,
            graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
        )
    if regions and scanned:
        # Keep the original pixels when a patch cannot be recovered. An
        # unconditional fallback rectangle would defeat transparent backgrounds.
        inpaint_scanned_lettering(page, regions)
    return (
        replace(
            source,
            text=[span for i, span in enumerate(source.text) if i not in replaced],
        ),
        replace(
            translated,
            text=[span for i, span in enumerate(translated.text) if i not in replaced],
        ),
    )


def draw_boxes(page: pymupdf.Page, boxes: list[ManualBox]) -> None:
    """Clip to the page and fit escaped, searchable text into each placement."""
    for box in boxes:
        if box.show_original:
            continue
        rect = _rect(box.bounds) & (page.rect * page.derotation_matrix)
        if rect.is_empty:
            raise ValueError("Text box outside the page")
        if box.background and box.background_opacity:
            red, green, blue = bytes.fromhex(box.background[1:])
            page.draw_rect(
                rect,
                color=None,
                fill=(red / 255, green / 255, blue / 255),
                fill_opacity=box.background_opacity,
            )
        if not box.text_opacity:
            continue
        family = box.font_family.casefold()
        weight = "bold" if "bold" in family else "normal"
        style = "italic" if "italic" in family or "oblique" in family else "normal"
        face = "serif" if "times" in family else "sans-serif"
        css = (
            f"body {{margin:0; padding:0; font-size:{box.font_size:g}pt;"
            f"font-family:{face}; font-style:{style}; font-weight:{weight};}}"
        )
        html = styled_lines(box.text)
        spare, _ = page.insert_htmlbox(
            rect, SubsetStory(html=html, user_css=css), opacity=box.text_opacity
        )
        if spare < 0:
            raise ValueError("Unable to fit text inside the box")
