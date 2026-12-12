from dataclasses import replace
from typing import cast

import pymupdf

from ...ocr2pdf.model.metadata import BoundingBox, PageMetadata
from ..model.layout_placement import LayoutPlacement

type TraceCharacter = tuple[
    int, tuple[int, int], tuple[float, float], tuple[float, float, float, float]
]


def cover_native_glyphs(
    page: pymupdf.Page, placements: list[LayoutPlacement], ocr: PageMetadata
) -> list[LayoutPlacement]:
    """Add native glyphs that a placement's OCR region holds but no erase box hit.

    Layout models often stop an erase box one glyph short, which leaves part
    of the original lettering beside the translation. A glyph is added only
    when its center lies inside this placement's OCR region and outside every
    other placement's OCR region.
    """
    glyphs = _visible_glyphs(page)
    if not glyphs:
        return placements
    sources = [
        [_rect(ocr.text[span_id].bounding_box) for span_id in placement.span_ids]
        for placement in placements
    ]
    result = placements.copy()
    for index, placement in enumerate(placements):
        erased = [_rect(region) for region in placement.erase_regions]
        missed = [
            glyph
            for glyph in glyphs
            if _holds(sources[index], glyph)
            and not any(
                _holds(regions, glyph)
                for other, regions in enumerate(sources)
                if other != index
            )
            and not any(glyph.intersects(region) for region in erased)
        ]
        if missed:
            result[index] = replace(
                placement,
                erase_regions=(
                    *placement.erase_regions,
                    *(BoundingBox(g.x0, g.y0, g.width, g.height) for g in missed),
                ),
            )
    return result


def _visible_glyphs(page: pymupdf.Page) -> list[pymupdf.Rect]:
    glyphs: list[pymupdf.Rect] = []
    for trace in page.get_texttrace():
        # Types 0 and 1 are filled and stroked text; invisible text needs no erasure.
        if trace["type"] not in (0, 1) or cast(float, trace["opacity"]) <= 0:
            continue
        for character in cast(list[TraceCharacter], trace["chars"]):
            glyph = pymupdf.Rect(character[3])
            if not glyph.is_empty and chr(character[0]).strip():
                glyphs.append(glyph)
    return glyphs


def _holds(regions: list[pymupdf.Rect], glyph: pymupdf.Rect) -> bool:
    center = (glyph.tl + glyph.br) / 2
    return any(region.contains(center) for region in regions)


def _rect(box: BoundingBox) -> pymupdf.Rect:
    return pymupdf.Rect(box.x, box.y, box.x + box.width, box.y + box.height)
