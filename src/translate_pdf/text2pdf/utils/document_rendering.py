"""Replace the text of a document page, block by block.

The layout of the page is known from OCR, so no model is asked for one. Each
translation starts where its source starts, in the same style, and may use the
free space after it.
"""

import logging
import unicodedata
from dataclasses import asdict, replace
from statistics import median

import pymupdf

from ...ocr2pdf.model.metadata import BoundingBox, PageMetadata
from ...ocr2pdf.model.text_fragment import TextFragment
from ...ocr2pdf.utils.text_fragments import read_native_fragments
from ...shared.document.utils.text_markup import formula_marks
from ...translate.model.metadata import TranslatedPageMetadata
from ..model.constant import (
    DOCUMENT_BODY_KINDS,
    DOCUMENT_JUSTIFIED_KINDS,
    DOCUMENT_SHARED_SCALE_FLOOR,
    DOCUMENT_SHARED_SCALE_TOLERANCE,
)
from ..model.document_block import DocumentBlock
from ..model.document_fit import DocumentFit
from ..model.font_asset import FontAsset
from ..model.text2pdf_config import Text2PdfConfig
from .document_erasure import erase_native_blocks
from .document_formulas import copy_places, restore_places
from .document_leaders import refill_leader
from .document_room import block_room, page_obstacles
from .document_story import (
    document_archive,
    draw_blocks,
    fit_block,
    fits_at,
    line_heights,
)
from .document_style import describe_block, span_box
from .lettering_inpaint import is_scanned_page
from .source_lettering import keeps_source_lettering
from .visual_lettering import _available_fonts, erase_lettering_regions

logger = logging.getLogger(__name__)

type Box = tuple[float, float, float, float]
type FittedBlock = tuple[DocumentBlock, DocumentFit]


def render_document_page(
    page: pymupdf.Page,
    ocr_page: PageMetadata,
    translated_page: TranslatedPageMetadata,
    config: Text2PdfConfig,
    fonts: tuple[FontAsset, ...],
) -> dict[str, object]:
    """Write the translations of a page and return where each one was placed."""
    if page.rotation:
        page.remove_rotation()
    fragments = read_native_fragments(page)
    boxes = [span_box(span) for span in ocr_page.text]
    owners = _fragment_owners(fragments, boxes)
    blocks = [
        _apply_config(
            describe_block(
                index,
                ocr_page,
                translated_page.text[index].translation.translation.strip(),
                owners.get(index, []),
                page.rect,
            ),
            config,
        )
        for index in _replaced_spans(ocr_page, translated_page, config)
    ]
    blocks = _justify_short_blocks(blocks)
    configured = _available_fonts(fonts, config.font_family) if config.font_family else ()
    archive = document_archive(configured)
    obstacles = page_obstacles(page, boxes)
    fitted: list[FittedBlock] = []
    fallbacks: list[dict[str, object]] = []
    for block in (refill_leader(item, archive, configured) for item in blocks):
        fit = fit_block(block, block_room(block, boxes, obstacles), archive, configured)
        if fit is None:
            fallbacks.append({"span_ids": [block.span_id], "mode": "source_preserved"})
            logger.warning(
                "Document block kept its source page: %s span_id: %s; "
                "the translation did not fit",
                ocr_page.page,
                block.span_id,
            )
        else:
            fitted.append((block, fit))
    fitted = _share_scales(fitted, archive, configured)
    if fitted:
        _replace_blocks(page, fitted, owners, archive, configured, config)
    return {
        "placements": [_placement(block, fit) for block, fit in fitted],
        "requested_placements": [],
        "layout_source": "document_blocks",
        "fallbacks": fallbacks,
    }


def _fragment_owners(
    fragments: list[TextFragment], boxes: list[Box]
) -> dict[int, list[TextFragment]]:
    """Assign each run of text to the smallest block around its middle."""
    owners: dict[int, list[TextFragment]] = {}
    for fragment in fragments:
        x0, y0, x1, y1 = fragment.bbox
        x, y = (x0 + x1) / 2, (y0 + y1) / 2
        holding = [
            ((box[2] - box[0]) * (box[3] - box[1]), index)
            for index, box in enumerate(boxes)
            if box[0] - 1 <= x <= box[2] + 1 and box[1] - 1 <= y <= box[3] + 1
        ]
        if holding:
            owners.setdefault(min(holding)[1], []).append(fragment)
    return owners


def _replaced_spans(
    ocr_page: PageMetadata,
    translated_page: TranslatedPageMetadata,
    config: Text2PdfConfig,
) -> list[int]:
    """Return the blocks to write; unchanged text keeps its printed form."""
    return [
        index
        for index, (source, translated) in enumerate(
            zip(ocr_page.text, translated_page.text, strict=True)
        )
        if translated.translation.translation.strip()
        and not keeps_source_lettering(
            source, translate_artwork_lettering=config.translate_artwork_lettering
        )
        and (
            config.redraw_unchanged
            or _normalized(translated.translation.translation)
            != _normalized(source.text)
        )
    ]


def _normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def _apply_config(block: DocumentBlock, config: Text2PdfConfig) -> DocumentBlock:
    return replace(
        block,
        text=" ".join(block.text.split()),
        size=config.font_size or block.size,
        color=block.color if config.preserve_style else config.text_color,
    )


def _justify_short_blocks(blocks: list[DocumentBlock]) -> list[DocumentBlock]:
    """Justify the short paragraphs of a page whose long ones are justified."""
    long = [block.alignment for block in blocks if block.rows > 2]
    if long.count("justify") * 2 <= len(long):
        return blocks
    return [
        replace(block, alignment="justify")
        if block.alignment == "left" and block.kind in DOCUMENT_JUSTIFIED_KINDS
        else block
        for block in blocks
    ]


def _share_scales(
    fitted: list[FittedBlock],
    archive: pymupdf.Archive,
    fonts: tuple[FontAsset, ...],
) -> list[FittedBlock]:
    """Give blocks that were printed in one size one size again."""
    groups: dict[tuple[str, int], list[float]] = {}
    for block, fit in fitted:
        groups.setdefault(_size_group(block), []).append(fit.scale)
    shared = {
        group: max(min(scales), median(scales) * DOCUMENT_SHARED_SCALE_FLOOR)
        for group, scales in groups.items()
    }
    result: list[FittedBlock] = []
    for block, fit in fitted:
        limit = shared[_size_group(block)] * DOCUMENT_SHARED_SCALE_TOLERANCE
        scale = min(fit.scale, limit)
        # Smaller text may leave enough room for a wider row pitch.
        wider = (
            replace(fit, scale=scale, line_height=line_height)
            for line_height in line_heights(block)
            if line_height > fit.line_height
        )
        final = next(
            (item for item in wider if fits_at(block, item, archive, fonts)),
            replace(fit, scale=scale),
        )
        result.append((block, final))
    return result


def _size_group(block: DocumentBlock) -> tuple[str, int]:
    if block.kind is None or block.kind in DOCUMENT_BODY_KINDS:
        return "body", round(block.size)
    return block.kind.value, round(block.size)


def _replace_blocks(
    page: pymupdf.Page,
    fitted: list[FittedBlock],
    owners: dict[int, list[TextFragment]],
    archive: pymupdf.Archive,
    fonts: tuple[FontAsset, ...],
    config: Text2PdfConfig,
) -> None:
    drawn = page.get_displaylist(annots=0)
    formulas = copy_places(
        drawn,
        [mark.bbox for block, _ in fitted for mark in formula_marks(block.text)],
    )
    try:
        if is_scanned_page(page) or not config.preserve_style:
            erase_lettering_regions(
                page,
                [
                    BoundingBox(x0, y0, x1 - x0, y1 - y0)
                    for x0, y0, x1, y1 in (block.bbox for block, _ in fitted)
                ],
                config,
            )
        else:
            lost = erase_native_blocks(
                page,
                [(block.bbox, owners.get(block.span_id, [])) for block, _ in fitted],
            )
            restore_places(page, drawn, lost)
        draw_blocks(page, fitted, formulas, archive, fonts)
    finally:
        if formulas is not None:
            formulas.close()


def _placement(block: DocumentBlock, fit: DocumentFit) -> dict[str, object]:
    x0, y0, x1, y1 = fit.room
    return {
        "span_ids": [block.span_id],
        "bounding_box": {"x": x0, "y": y0, "width": x1 - x0, "height": y1 - y0},
        "style": {
            key: value
            for key, value in asdict(block).items()
            if key in {"family", "bold", "italic", "color", "alignment"}
        },
        "preferred_font_size": block.size,
        "font_size": block.size * fit.scale,
        "line_height": fit.line_height,
        "placement_mode": "document_block",
    }
