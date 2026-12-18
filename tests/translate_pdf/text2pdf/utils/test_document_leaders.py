import pytest

from translate_pdf.ocr2pdf.model.text_region_kind import TextRegionKind
from translate_pdf.text2pdf.model.document_block import DocumentBlock
from translate_pdf.text2pdf.model.document_fit import DocumentFit
from translate_pdf.text2pdf.utils.document_leaders import refill_leader
from translate_pdf.text2pdf.utils.document_story import document_archive, fits_at

SIZE = 10.0


def _block(text: str, *, rows: int = 1, right: float = 250.0) -> DocumentBlock:
    return DocumentBlock(
        0,
        TextRegionKind.PARAGRAPH,
        text,
        (50.0, 100.0, right, 112.0),
        107.0,
        rows,
        SIZE,
        1.2,
        "serif",
        False,
        False,
        "#000000",
        "left",
    )


def _row(block: DocumentBlock) -> DocumentFit:
    x0, y0, x1, _ = block.bbox
    return DocumentFit((x0, y0, x1, y0 + block.size), 1.0, block.line_height)


@pytest.mark.parametrize(
    "text",
    ["Plain entry 12", "Short dots .... 12"],
)
def test_text_without_a_leader_is_left_alone(text: str) -> None:
    block = _block(text)

    assert refill_leader(block, document_archive(()), ()) is block


def test_a_leader_over_several_rows_is_left_alone() -> None:
    block = _block("Entry ........ 12", rows=2)

    assert refill_leader(block, document_archive(()), ()) is block


def test_the_dots_are_refilled_to_the_room_the_row_has() -> None:
    archive = document_archive(())
    block = _block("Chapter one .......... 12")

    filled = refill_leader(block, archive, ())

    assert filled.text.startswith("Chapter one . ")
    assert filled.text.endswith(" 12")
    assert fits_at(filled, _row(block), archive, ())
    # One more dot would not fit on the row.
    dots = filled.text.count(".")
    longer = block.__class__(
        **{**filled.__dict__, "text": f"Chapter one {'. ' * (dots + 1)}12"}
    )
    assert not fits_at(longer, _row(block), archive, ())


def test_a_wider_row_gets_more_dots() -> None:
    archive = document_archive(())
    narrow = refill_leader(_block("Entry ...... 5", right=150.0), archive, ())
    wide = refill_leader(_block("Entry ...... 5", right=300.0), archive, ())

    assert wide.text.count(".") > narrow.text.count(".")


def test_other_dot_marks_are_used_for_the_leader_too() -> None:
    archive = document_archive(())

    filled = refill_leader(_block("Entry \u00b7\u00b7\u00b7\u00b7\u00b7\u00b7 5"), archive, ())

    assert "\u00b7 \u00b7" in filled.text
    assert "." not in filled.text


def test_a_row_too_narrow_for_dots_keeps_the_entry_and_its_number() -> None:
    archive = document_archive(())

    filled = refill_leader(_block("Entry ...... 5", right=80.0), archive, ())

    assert filled.text == "Entry 5"
