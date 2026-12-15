"""Debug copies of each page, outlining the boxes of the OCR and text steps."""

from pathlib import Path
from typing import cast

import pymupdf

from ...ocr2pdf.model.metadata import BoundingBox, PageMetadata
from ...ocr2pdf.model.text_region_kind import TextRegionKind
from ..model.constant import (
    DEBUG_LEGEND_FONT_SIZE_RATIO,
    DEBUG_LEGEND_MINIMUM_FONT_SIZE,
    DEBUG_LEGEND_ROW_RATIO,
    DEBUG_LEGEND_TITLE,
    DEBUG_OCR_STEP_LABEL,
    DEBUG_OUTLINE_WIDTH,
    DEBUG_REGION_COLORS,
    DEBUG_TEXT_STEP_LABEL,
    DEBUG_UNCLASSIFIED_LABEL,
)
from ..model.placement_record import PlacementRecord


def draw_debug_overlay(
    document: pymupdf.Document,
    source_pdf: Path,
    ocr_pages: dict[int, PageMetadata],
    page_plans: dict[int, dict[str, object]],
) -> None:
    """Show each page as an OCR step and a text step, then append a color legend.

    The OCR step copy is the source page with every OCR box. The text step copy is
    the rendered page with every box that received translated text.
    """
    with pymupdf.open(source_pdf) as source:
        # Start from the last page so inserted copies do not shift the ones left.
        for page_number, ocr_page in sorted(ocr_pages.items(), reverse=True):
            index = page_number - 1
            _annotate_page(
                document[index],
                DEBUG_TEXT_STEP_LABEL,
                _text_boxes(ocr_page, page_plans[page_number]),
            )
            document.insert_pdf(source, from_page=index, to_page=index, start_at=index)
            _annotate_page(
                document[index],
                DEBUG_OCR_STEP_LABEL,
                [(span.bounding_box, span.kind) for span in ocr_page.text],
            )
    _append_legend(document)


def _text_boxes(
    ocr_page: PageMetadata, plan: dict[str, object]
) -> list[tuple[BoundingBox, TextRegionKind | None]]:
    # Preserved pages and untranslated regions have no placement, so no outline.
    placements = cast(list[PlacementRecord], plan.get("placements", []))
    return [
        (
            BoundingBox(**placement["bounding_box"]),
            ocr_page.text[placement["span_ids"][0]].kind,
        )
        for placement in placements
    ]


def _annotate_page(
    page: pymupdf.Page,
    label: str,
    boxes: list[tuple[BoundingBox, TextRegionKind | None]],
) -> None:
    # Boxes follow the displayed page. PyMuPDF misplaces shapes drawn on a page
    # that is both rotated and cropped, so draw while it is unrotated.
    rotation, to_unrotated = page.rotation, page.derotation_matrix
    font_size = _font_size(page.rect.width)
    page.set_rotation(0)
    page.wrap_contents()
    for box, kind in boxes:
        displayed = pymupdf.Rect(box.x, box.y, box.x + box.width, box.y + box.height)
        page.draw_rect(
            displayed * to_unrotated,
            color=DEBUG_REGION_COLORS[kind],
            width=DEBUG_OUTLINE_WIDTH,
        )
    background = pymupdf.Rect(
        0,
        0,
        pymupdf.get_text_length(label, fontsize=font_size) + font_size,
        font_size * DEBUG_LEGEND_ROW_RATIO,
    )
    page.draw_rect(background * to_unrotated, color=(0, 0, 0), fill=(1, 1, 1))
    page.insert_text(
        pymupdf.Point(font_size / 2, font_size * 1.15) * to_unrotated,
        label,
        fontsize=font_size,
        rotate=rotation,
    )
    page.set_rotation(rotation)


def _font_size(page_width: float) -> float:
    return max(DEBUG_LEGEND_MINIMUM_FONT_SIZE, page_width * DEBUG_LEGEND_FONT_SIZE_RATIO)


def _append_legend(document: pymupdf.Document) -> None:
    """Add a short page, so the legend never covers document content."""
    width = document[-1].rect.width
    font_size = _font_size(width)
    row_height = font_size * DEBUG_LEGEND_ROW_RATIO
    page = document.new_page(
        width=width, height=row_height * (len(DEBUG_REGION_COLORS) + 2)
    )

    baseline = row_height
    page.insert_text((font_size, baseline), DEBUG_LEGEND_TITLE, fontsize=font_size)
    for kind, color in DEBUG_REGION_COLORS.items():
        baseline += row_height
        page.draw_rect(
            pymupdf.Rect(font_size, baseline - font_size, font_size * 2, baseline),
            color=color,
            fill=color,
        )
        label = DEBUG_UNCLASSIFIED_LABEL if kind is None else kind.value
        page.insert_text(
            (font_size * 3, baseline), label.replace("_", " "), fontsize=font_size
        )
