import pymupdf

from translate_pdf.ocr2pdf.model.metadata import BoundingBox, PageMetadata, TextMetadata
from translate_pdf.text2pdf.model.layout_placement import LayoutPlacement
from translate_pdf.text2pdf.utils.native_glyph_erasure import cover_native_glyphs


def _placement(span_id: int, erase: BoundingBox) -> LayoutPlacement:
    return LayoutPlacement((span_id,), erase, (erase,), 0, 10, "#000000", "#ffffff", "center", False, False, 0)


def _ocr(*boxes: BoundingBox) -> PageMetadata:
    return PageMetadata(1, [TextMetadata(str(index), None, "12px", box) for index, box in enumerate(boxes)])


def test_page_without_visible_glyphs_keeps_placements() -> None:
    document = pymupdf.open()
    page = document.new_page(width=200, height=200)
    page.insert_text((20, 40), "hidden", render_mode=3)
    page.insert_text((20, 80), "clear", fill_opacity=0)
    placement = _placement(0, BoundingBox(10, 20, 100, 80))

    assert cover_native_glyphs(page, [placement], _ocr(BoundingBox(10, 20, 100, 80))) == [placement]
    document.close()


def test_missed_glyphs_inside_only_their_own_ocr_region_are_added() -> None:
    document = pymupdf.open()
    page = document.new_page(width=300, height=200)
    page.insert_text((20, 50), "AB C", fontsize=12)
    page.insert_text((200, 50), "Z", fontsize=12)
    glyphs = [
        pymupdf.Rect(character[3])
        for trace in page.get_texttrace()
        for character in trace["chars"]
    ]
    first, second, _, third, z = glyphs
    own = BoundingBox(15, 30, 60, 30)
    other = BoundingBox(190, 30, 30, 30)
    # Erases only "A"; "B" and "C" are inside its OCR region, the space is skipped.
    covering_a = _placement(0, BoundingBox(first.x0, first.y0, first.width, first.height))
    # Already erases "Z" in its own region.
    covering_z = _placement(1, BoundingBox(z.x0, z.y0, z.width, z.height))

    result = cover_native_glyphs(page, [covering_a, covering_z], _ocr(own, other))

    added = result[0].erase_regions[1:]
    assert [pymupdf.Rect(box.x, box.y, box.x + box.width, box.y + box.height) for box in added] == [
        second,
        third,
    ]
    assert result[1] == covering_z
    document.close()


def test_glyphs_shared_with_another_ocr_region_are_left_alone() -> None:
    document = pymupdf.open()
    page = document.new_page(width=300, height=200)
    page.insert_text((20, 50), "AB", fontsize=12)
    region = BoundingBox(15, 30, 60, 30)
    placement = _placement(0, BoundingBox(0, 0, 1, 1))
    neighbour = _placement(1, BoundingBox(0, 0, 1, 1))

    assert cover_native_glyphs(page, [placement, neighbour], _ocr(region, region)) == [placement, neighbour]
    document.close()
