import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pymupdf
import pytest
from PIL import Image

from translate_pdf.shared.pdf.model.page_range_error import PageRangeError
from translate_pdf.shared.pdf.model.pdf_compression import PdfCompression
from translate_pdf.shared.pdf.model.pdf_validation_error import PdfValidationError
from translate_pdf.shared.pdf.utils.page_tools import (
    arrange_pdf,
    compress_pdf,
    merge_pdfs,
    rotate_pdf,
    split_pdf,
)
from translate_pdf.shared.pdf.utils.validation import validate_pdf

RED = (255, 0, 0)
WHITE = (255, 255, 255)
MODULES_TOO_HEAVY = ("litellm", "rapidocr", "onnxruntime", "psycopg2", "cv2")


def _write_pdf(path: Path, *texts: str, title: str = "") -> Path:
    """Write one page of 200 x 400 points per text, with a red top left corner."""
    with pymupdf.open() as document:
        for text in texts:
            page = document.new_page(width=200, height=400)
            page.insert_text((72, 200), text)
            page.draw_rect((0, 0, 20, 20), color=(1, 0, 0), fill=(1, 0, 0))
        document.set_metadata({"title": title})
        document.save(path)
    return path


def _texts(path: Path) -> list[str]:
    assert validate_pdf(path) > 0
    with pymupdf.open(path) as document:
        return [page.get_text().strip() for page in document]


def _corners(page: pymupdf.Page) -> dict[str, tuple[int, ...]]:
    pixmap = page.get_pixmap()
    right, bottom = pixmap.width - 5, pixmap.height - 5
    return {
        "top left": pixmap.pixel(5, 5),
        "top right": pixmap.pixel(right, 5),
        "bottom right": pixmap.pixel(right, bottom),
        "bottom left": pixmap.pixel(5, bottom),
    }


def test_merge_joins_pages_outlines_and_metadata(tmp_path: Path) -> None:
    first = _write_pdf(tmp_path / "1.pdf", "a", "b", title="First")
    second = _write_pdf(tmp_path / "2.pdf", "c", title="Second")
    with pymupdf.open(second) as document:
        document.set_toc([[1, "chapter", 1]])
        document.saveIncr()

    assert merge_pdfs([first, second, first], tmp_path / "new.pdf") == 5

    assert _texts(tmp_path / "new.pdf") == ["a", "b", "c", "a", "b"]
    with pymupdf.open(tmp_path / "new.pdf") as merged:
        assert merged.get_toc() == [[1, "chapter", 3]]
        assert merged.metadata is not None
        assert merged.metadata["title"] == "First"


def test_merge_refuses_too_many_pages(tmp_path: Path) -> None:
    source = _write_pdf(tmp_path / "source.pdf", *["page"] * 751)

    with pytest.raises(PdfValidationError, match="1500 page limit$"):
        merge_pdfs([source, source], tmp_path / "new.pdf")

    assert not (tmp_path / "new.pdf").exists()


def test_merge_needs_a_source(tmp_path: Path) -> None:
    with pytest.raises(PdfValidationError, match="at least one PDF$"):
        merge_pdfs([], tmp_path / "new.pdf")


def test_split_writes_ranges_that_sort_by_name(tmp_path: Path) -> None:
    source = _write_pdf(tmp_path / "source.pdf", "a", "b", "c", "d")

    parts = split_pdf(source, [(3, 4), (1, 3), (2, 2)], tmp_path / "parts")

    assert [part.name for part in parts] == [
        "001_pages-3-4.pdf",
        "002_pages-1-3.pdf",
        "003_pages-2-2.pdf",
    ]
    assert sorted((tmp_path / "parts").iterdir()) == list(parts)
    assert [_texts(part) for part in parts] == [["c", "d"], ["a", "b", "c"], ["b"]]


@pytest.mark.parametrize("ranges", [[], [(2, 1)], [(1, 2), (2, 3)], [(0, 1)], [(1, 10**15)]])
def test_split_refuses_ranges_outside_the_pdf(
    tmp_path: Path, ranges: list[tuple[int, int]]
) -> None:
    source = _write_pdf(tmp_path / "source.pdf", "a", "b")

    with pytest.raises(PageRangeError):
        split_pdf(source, ranges, tmp_path / "parts")

    assert not (tmp_path / "parts").exists()


def test_arrange_reorders_repeats_and_removes_pages(tmp_path: Path) -> None:
    source = _write_pdf(tmp_path / "source.pdf", "a", "b", "c")

    assert arrange_pdf(source, [3, 1, 3], tmp_path / "new.pdf") == 3

    assert _texts(tmp_path / "new.pdf") == ["c", "a", "c"]


@pytest.mark.parametrize("pages", [[], [0], [1, 3]])
def test_arrange_and_rotate_refuse_pages_outside_the_pdf(
    tmp_path: Path, pages: list[int]
) -> None:
    source = _write_pdf(tmp_path / "source.pdf", "a", "b")

    with pytest.raises(PageRangeError):
        arrange_pdf(source, pages, tmp_path / "new.pdf")
    with pytest.raises(PageRangeError):
        rotate_pdf(source, 1, pages, tmp_path / "new.pdf")


def test_arrange_refuses_too_many_pages(tmp_path: Path) -> None:
    source = _write_pdf(tmp_path / "source.pdf", "a")

    with pytest.raises(PdfValidationError, match="1500 page limit$"):
        arrange_pdf(source, [1] * 1501, tmp_path / "new.pdf")


@pytest.mark.parametrize(
    ("quarter_turns", "red_corner"),
    [(1, "top right"), (2, "bottom right"), (3, "bottom left"), (4, "top left")],
)
def test_rotate_turns_all_pages_clockwise(
    tmp_path: Path, quarter_turns: int, red_corner: str
) -> None:
    source = _write_pdf(tmp_path / "source.pdf", "a", "b")

    assert rotate_pdf(source, quarter_turns, None, tmp_path / "new.pdf") == 2

    with pymupdf.open(tmp_path / "new.pdf") as document:
        for page in document:
            corners = _corners(page)
            assert corners.pop(red_corner) == RED
            assert set(corners.values()) == {WHITE}


def test_rotate_adds_to_the_rotation_of_the_selected_pages(tmp_path: Path) -> None:
    source = _write_pdf(tmp_path / "source.pdf", "a", "b", "c")
    rotate_pdf(source, 3, [2], tmp_path / "turned.pdf")

    # Naming a page twice still turns it once.
    rotate_pdf(tmp_path / "turned.pdf", 2, [2, 3, 3], tmp_path / "new.pdf")

    with pymupdf.open(tmp_path / "new.pdf") as document:
        assert [page.rotation for page in document] == [0, 90, 180]


def _write_photo_scan(path: Path) -> Path:
    noise = Image.effect_noise((1240, 1754), 30)
    photo = Image.merge("RGB", (noise, noise.rotate(180), Image.new("L", noise.size, 90)))
    photo.save(path.with_suffix(".jpg"), quality=95)
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_image(page.rect, filename=path.with_suffix(".jpg"))
        document.save(path)
    return path


def test_compress_shrinks_photos_more_with_every_level(tmp_path: Path) -> None:
    source = _write_photo_scan(tmp_path / "source.pdf")
    sizes = [source.stat().st_size]
    for level in PdfCompression:
        destination = tmp_path / f"{level}.pdf"
        assert compress_pdf(source, level, destination) == 1
        assert validate_pdf(destination) == 1
        sizes.append(destination.stat().st_size)

    assert sizes == sorted(set(sizes), reverse=True)


def test_compress_subsets_fonts(tmp_path: Path) -> None:
    source = tmp_path / "source.pdf"
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_font(fontname="F0", fontbuffer=pymupdf.Font("cjk").buffer)
        page.insert_text((72, 72), "Example 漢字", fontname="F0")
        look = page.get_pixmap().samples
        document.save(source, deflate=True)

    compress_pdf(source, PdfCompression.LOW, tmp_path / "new.pdf")

    assert (tmp_path / "new.pdf").stat().st_size < source.stat().st_size / 20
    assert _texts(tmp_path / "new.pdf") == ["Example 漢字"]
    with pymupdf.open(tmp_path / "new.pdf") as document:
        assert document[0].get_pixmap().samples == look


def test_compress_keeps_the_bytes_when_nothing_is_gained(tmp_path: Path) -> None:
    source = _write_pdf(tmp_path / "source.pdf", "a", "b")
    compress_pdf(source, PdfCompression.HIGH, tmp_path / "small.pdf")

    compress_pdf(tmp_path / "small.pdf", PdfCompression.HIGH, tmp_path / "new.pdf")

    content = (tmp_path / "new.pdf").read_bytes()
    assert content == (tmp_path / "small.pdf").read_bytes()


def test_compress_never_returns_a_damaged_source(tmp_path: Path) -> None:
    source = _write_pdf(tmp_path / "source.pdf", "a")
    compress_pdf(source, PdfCompression.HIGH, tmp_path / "small.pdf")
    damaged = tmp_path / "damaged.pdf"
    damaged.write_bytes(
        (tmp_path / "small.pdf").read_bytes().replace(b"startxref\n", b"startxref\n9")
    )

    compress_pdf(damaged, PdfCompression.HIGH, tmp_path / "new.pdf")

    assert _texts(tmp_path / "new.pdf") == ["a"]


def _merge(source: Path, destination: Path) -> None:
    merge_pdfs([source], destination)


def _split(source: Path, destination: Path) -> None:
    split_pdf(source, [(1, 1)], destination)


def _compress(source: Path, destination: Path) -> None:
    compress_pdf(source, PdfCompression.LOW, destination)


def _rotate(source: Path, destination: Path) -> None:
    rotate_pdf(source, 1, None, destination)


def _arrange(source: Path, destination: Path) -> None:
    arrange_pdf(source, [1], destination)


@pytest.mark.parametrize("tool", [_merge, _split, _compress, _rotate, _arrange])
def test_unusable_sources_are_refused(
    tmp_path: Path, tool: Callable[[Path, Path], None]
) -> None:
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"private text")
    locked = tmp_path / "locked.pdf"
    with pymupdf.open() as document:
        document.new_page()
        document.save(
            locked, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="a", owner_pw="b"
        )

    for source in (broken, locked):
        with pytest.raises(PdfValidationError) as error:
            tool(source, tmp_path / "new.pdf")
        assert "private" not in str(error.value)

    assert not (tmp_path / "new.pdf").exists()


@pytest.mark.parametrize("module", ["page_tools", "image_pages"])
def test_importing_the_tools_stays_light(module: str) -> None:
    code = (
        f"import sys, translate_pdf.shared.pdf.utils.{module}; "
        f"print([name for name in {MODULES_TOO_HEAVY!r} if name in sys.modules])"
    )

    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, check=True, text=True
    )

    assert result.stdout.strip() == "[]"
