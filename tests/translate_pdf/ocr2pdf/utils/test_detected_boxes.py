from translate_pdf.ocr2pdf.model.metadata import BoundingBox, TextMetadata, TextSpan
from translate_pdf.ocr2pdf.utils.detected_boxes import snap_to_detected_lines


def _span(text: str, x0: float, y0: float, x1: float, y1: float) -> TextMetadata:
    return TextMetadata(text, None, "30px", BoundingBox(x0, y0, x1 - x0, y1 - y0))


def _line(text: str, x0: float, y0: float, x1: float, y1: float, size: float) -> TextSpan:
    return {"text": text, "font": "", "size": size, "bbox": (x0, y0, x1, y1)}


def _box(span: TextMetadata) -> tuple[float, float, float, float]:
    box = span.bounding_box
    return (
        round(box.x),
        round(box.y),
        round(box.x + box.width),
        round(box.y + box.height),
    )


def test_box_and_size_come_from_the_lines_inside_it() -> None:
    span = _span("こんな\n場所で", 90, 90, 210, 260)
    lines = [
        _line("こんな", 160, 100, 200, 220, 40),
        _line("場所で", 110, 100, 150, 230, 38),
        _line("ばしょ", 150, 100, 158, 140, 9),
    ]

    snapped = snap_to_detected_lines([span], lines)[0]

    assert _box(snapped) == (110, 100, 200, 230)
    assert snapped.font_size == "39px"
    assert snapped.text == span.text


def test_box_is_kept_when_too_little_text_was_measured() -> None:
    span = _span("こんな場所で生きてたくない", 0, 0, 100, 300)
    lines = [_line("こんな", 60, 0, 100, 120, 40)]

    assert snap_to_detected_lines([span], lines) == [span]
    assert snap_to_detected_lines([span], []) == [span]


def test_lines_belong_to_the_smallest_box_holding_most_of_them() -> None:
    outer = _span("外側のテキスト内側", 0, 0, 300, 300)
    inner = _span("内側", 100, 100, 160, 220)
    lines = [
        _line("内側", 110, 110, 150, 210, 40),
        _line("", 0, 0, 0, 0, 40),
        _line("遠く", 500, 500, 540, 600, 40),
        _line("端", 290, 0, 330, 40, 40),
    ]

    snapped_outer, snapped_inner = snap_to_detected_lines([outer, inner], lines)

    assert snapped_outer == outer
    assert _box(snapped_inner) == (110, 110, 150, 210)


def test_columns_beside_a_narrow_model_box_join_it() -> None:
    # Page 7 of the One Piece sample: the model box held one of three columns.
    span = _span("巨人族とは\nいえただの\n“生物”が", 179, 562, 236, 726)
    lines = [
        _line("巨人族とは", 179, 562, 223, 726, 43.6),
        _line("きょじんぞく", 213, 566, 236, 665, 22.9),
        _line("いえただの", 135, 560, 191, 726, 55.8),
        _line("“生物”が", 95, 548, 143, 683, 48.2),
        _line("せいぶつ", 128, 564, 152, 636, 24.5),
    ]

    snapped = snap_to_detected_lines([span], lines)[0]

    assert _box(snapped) == (95, 548, 236, 726)


def test_rows_below_a_box_join_it_and_single_characters_count() -> None:
    span = _span("Hello there\nfriend\n!", 0, 0, 200, 30)
    lines = [
        _line("Hello there", 0, 0, 200, 30, 30),
        _line("friend", 40, 32, 160, 62, 30),
        _line("!", 90, 64, 100, 94, 30),
    ]

    snapped = snap_to_detected_lines([span], lines)[0]

    assert _box(snapped)[3] >= 62


def test_unrelated_far_ambiguous_and_ruby_lines_stay_out() -> None:
    left = _span("いえただの生物が", 0, 0, 40, 200)
    right = _span("生物がいた", 120, 0, 160, 200)
    lines = [
        _line("いえただの", 0, 0, 40, 200, 40),
        _line("生物がいた", 120, 0, 160, 200, 40),
        # Beside both spans: left alone.
        _line("生物が", 70, 0, 90, 200, 40),
        # Ruby beside the left span.
        _line("いえ", 42, 0, 50, 60, 10),
        # Text not in any reading, and a line far away.
        _line("ゴゴゴ", 42, 0, 60, 200, 40),
        _line("いえただの", 600, 0, 640, 200, 40),
    ]

    snapped_left, snapped_right = snap_to_detected_lines([left, right], lines)

    assert _box(snapped_left) == (0, 0, 40, 200)
    assert _box(snapped_right) == (120, 0, 160, 200)


def test_box_reaches_toward_the_model_box_for_skipped_lines() -> None:
    # The detector skips a column of only "!!" and a whole column "こと!!!".
    punctuation = _span("今やるべき\n事がある\n!!", 600, 560, 770, 690)
    missed = _span("これから\n私たちに\nおきる\nこと!!!", 150, 1020, 350, 1185)
    lines = [
        _line("事がある", 649, 568, 689, 690, 40),
        _line("やるべき", 691, 568, 730, 690, 39),
        _line("今", 728, 570, 761, 609, 33),
        _line("おきる", 199, 1027, 250, 1149, 51),
        _line("私たちに", 241, 1024, 295, 1183, 54),
        _line("これから", 293, 1026, 348, 1183, 55),
    ]

    first, second = snap_to_detected_lines([punctuation, missed], lines)

    assert _box(first)[0] < 600
    assert _box(second)[0] < 150


def test_horizontal_box_reaches_below_for_a_skipped_line() -> None:
    span = _span("What?\n...", 0, 0, 200, 80)
    lines = [_line("What?", 10, 5, 190, 35, 30)]

    snapped = snap_to_detected_lines([span], lines)[0]

    assert _box(snapped)[3] > 80
    assert _box(snapped)[0] == 10
