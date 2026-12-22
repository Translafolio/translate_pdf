from pathlib import Path

import pymupdf
import pytest

from translate_pdf.shared.pdf.utils.font_subsetting import can_subset_fonts


def _write_pdf(path: Path, *, embed: bool = True, subset: bool = False) -> Path:
    with pymupdf.open() as document:
        page = document.new_page()
        if embed:
            page.insert_font(
                fontname="F0", fontbuffer=pymupdf.Font("cjk").buffer
            )
            page.insert_text((72, 72), "Example", fontname="F0", fontsize=40)
        if subset:
            document.subset_fonts()
        document.save(path)
    return path


def test_whole_fonts_can_be_subset(tmp_path: Path) -> None:
    assert can_subset_fonts(_write_pdf(tmp_path / "source.pdf"))


def test_nothing_to_subset(tmp_path: Path) -> None:
    assert not can_subset_fonts(_write_pdf(tmp_path / "none.pdf", embed=False))
    assert not can_subset_fonts(_write_pdf(tmp_path / "subset.pdf", subset=True))


def test_fonts_of_a_form_stay_whole(tmp_path: Path) -> None:
    source = _write_pdf(tmp_path / "source.pdf")
    with pymupdf.open(source) as document:
        widget = pymupdf.Widget()
        widget.field_name = "name"
        widget.field_type = pymupdf.PDF_WIDGET_TYPE_TEXT
        widget.rect = pymupdf.Rect(100, 100, 200, 120)
        document[0].add_widget(widget)
        document.saveIncr()

    assert not can_subset_fonts(source)


def test_fonts_stay_whole_when_the_page_would_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _write_pdf(tmp_path / "source.pdf")

    def damage(document: pymupdf.Document) -> None:
        document[0].draw_rect((0, 0, 100, 100), fill=(0, 0, 0))

    monkeypatch.setattr(pymupdf.Document, "subset_fonts", damage)

    assert not can_subset_fonts(source)


def test_fonts_stay_whole_when_subsetting_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _write_pdf(tmp_path / "source.pdf")

    def fail(document: pymupdf.Document) -> None:
        raise RuntimeError("private")

    monkeypatch.setattr(pymupdf.Document, "subset_fonts", fail)

    assert not can_subset_fonts(source)


def test_the_checked_pages_reach_the_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source.pdf"
    font = pymupdf.Font("cjk").buffer
    with pymupdf.open() as document:
        for _ in range(39):
            page = document.new_page()
            page.insert_font(fontname="F0", fontbuffer=font)
            page.insert_text((72, 72), "Example", fontname="F0")
        document.save(source, garbage=4, deflate=True)

    def damage(document: pymupdf.Document) -> None:
        document[-1].draw_rect((0, 0, 100, 100), fill=(0, 0, 0))

    monkeypatch.setattr(pymupdf.Document, "subset_fonts", damage)

    assert not can_subset_fonts(source)
