import pymupdf

from translate_pdf.ocr2pdf.model.text_region_kind import TextRegionKind
from translate_pdf.text2pdf.model.document_block import DocumentBlock
from translate_pdf.text2pdf.utils.document_room import block_room, page_obstacles

SIZE = 10.0


def _block(
    bbox: tuple[float, float, float, float],
    *,
    rows: int = 1,
    alignment: str = "left",
) -> DocumentBlock:
    return DocumentBlock(
        0,
        TextRegionKind.PARAGRAPH,
        "text",
        bbox,
        bbox[1] + 7,
        rows,
        SIZE,
        1.2,
        "serif",
        False,
        False,
        "#000000",
        alignment,
    )


def _page() -> pymupdf.Page:
    return pymupdf.open().new_page(width=400, height=600)


def _picture(page: pymupdf.Page, rect: pymupdf.Rect) -> None:
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 4, 4), False)
    pixmap.clear_with(180)
    page.insert_image(rect, pixmap=pixmap)


def test_the_text_boxes_come_first_among_the_obstacles() -> None:
    boxes = [(50.0, 50.0, 200.0, 80.0)]

    assert page_obstacles(_page(), boxes) == boxes


def test_pictures_and_drawn_lines_are_obstacles() -> None:
    page = _page()
    _picture(page, pymupdf.Rect(250, 100, 350, 200))
    page.draw_line((50, 300), (350, 300))
    boxes = [(50.0, 50.0, 200.0, 80.0)]

    obstacles = page_obstacles(page, boxes)

    assert obstacles[0] == boxes[0]
    assert any(
        abs(x0 - 250) < 1 and abs(x1 - 350) < 1 for x0, _, x1, _ in obstacles[1:]
    )
    assert any(abs(y0 - 300) < 2 and x1 - x0 > 250 for x0, y0, x1, _ in obstacles[1:])
    assert len(obstacles) == 3


def test_a_rule_inside_a_block_goes_away_with_its_text() -> None:
    page = _page()
    page.draw_line((60, 70), (150, 70))
    boxes = [(50.0, 50.0, 200.0, 80.0)]

    assert page_obstacles(page, boxes) == boxes


def test_a_lone_row_may_fill_the_column_it_stands_in() -> None:
    block = _block((50, 100, 150, 112))
    boxes = [block.bbox, (50.0, 130.0, 300.0, 200.0)]

    # The text below it, in the same column, ends the room above it.
    assert block_room(block, boxes, boxes) == (50, 100, 300, 130 - SIZE * 0.35)


def test_a_lone_row_stops_short_of_an_item_beside_it() -> None:
    block = _block((50, 100, 150, 112))
    beside = (200.0, 95.0, 260.0, 115.0)
    boxes = [block.bbox, beside]

    x0, _, x1, _ = block_room(block, boxes, [*boxes])

    assert x0 == 50
    assert x1 == 200 - SIZE * 0.8


def test_a_lone_row_stops_after_an_item_on_its_left() -> None:
    block = _block((150, 100, 250, 112))
    beside = (50.0, 95.0, 100.0, 115.0)
    boxes = [block.bbox, beside]

    x0, _, x1, _ = block_room(block, boxes, [*boxes])

    # It may not grow left over the item, and keeps its own start.
    assert x0 == 150
    assert x1 == 250


def test_a_lone_row_stays_inside_a_frame_around_it() -> None:
    block = _block((60, 100, 150, 112))
    frame = (40.0, 90.0, 320.0, 130.0)
    boxes = [block.bbox, (60.0, 150.0, 400.0, 160.0)]

    _, _, x1, _ = block_room(block, boxes, [*boxes, frame])

    assert x1 == 320 - SIZE * 0.8


def test_a_centered_row_grows_equally_to_both_sides() -> None:
    block = _block((150, 100, 250, 112), alignment="center")
    boxes = [block.bbox, (100.0, 150.0, 300.0, 200.0)]

    x0, _, x1, _ = block_room(block, boxes, boxes)

    assert (x0 + x1) / 2 == 200
    assert (x0, x1) == (100, 300)


def test_a_centered_row_never_shrinks_below_its_own_width() -> None:
    block = _block((150, 100, 250, 112), alignment="center")
    boxes = [block.bbox, (190.0, 150.0, 210.0, 200.0)]

    x0, _, x1, _ = block_room(block, boxes, boxes)

    assert (x0, x1) == (150, 250)


def test_a_block_of_several_rows_keeps_its_width() -> None:
    block = _block((50, 100, 150, 140), rows=3)
    boxes = [block.bbox, (50.0, 300.0, 350.0, 400.0)]

    x0, _, x1, _ = block_room(block, boxes, boxes)

    assert (x0, x1) == (50, 150)


def test_the_room_ends_above_the_next_obstacle_below() -> None:
    block = _block((50, 100, 150, 140), rows=3)
    below = (60.0, 200.0, 140.0, 220.0)
    boxes = [block.bbox, below, (50.0, 500.0, 150.0, 520.0)]

    _, y0, _, y1 = block_room(block, boxes, boxes)

    assert y0 == 100
    assert y1 == 200 - SIZE * 0.35


def test_obstacles_beside_the_block_do_not_limit_its_height() -> None:
    block = _block((50, 100, 150, 140), rows=3)
    beside = (160.0, 200.0, 260.0, 220.0)
    boxes = [block.bbox, beside, (50.0, 500.0, 150.0, 520.0)]

    assert block_room(block, boxes, boxes)[3] == 500 - SIZE * 0.35


def test_a_panel_around_the_block_limits_its_height_too() -> None:
    block = _block((50, 100, 150, 140), rows=3)
    panel = (40.0, 90.0, 160.0, 300.0)
    boxes = [block.bbox, (50.0, 500.0, 150.0, 520.0)]

    assert block_room(block, boxes, [*boxes, panel])[3] == 300 - SIZE * 0.35


def test_the_room_is_never_shorter_than_the_block_itself() -> None:
    block = _block((50, 100, 150, 140), rows=3)
    close = (60.0, 141.0, 140.0, 160.0)
    boxes = [block.bbox, close]

    assert block_room(block, boxes, boxes)[3] == 140


def test_an_obstacle_overlapping_the_block_without_framing_it_is_ignored() -> None:
    block = _block((50, 100, 150, 112))
    crossing = (100.0, 105.0, 200.0, 120.0)
    boxes = [block.bbox]

    assert block_room(block, boxes, [*boxes, crossing]) == (50, 100, 150, 112)
