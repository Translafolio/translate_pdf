from io import BytesIO
from pathlib import Path
from traceback import format_exception

import pymupdf
import pytest
from PIL import Image

from translate_pdf.shared.pdf.model.constant import (
    PDF_PREVIEW_MAX_HEIGHT_PX,
    PDF_PREVIEW_WIDTH_PX,
)
from translate_pdf.shared.pdf.model.pdf_validation_error import PdfValidationError
from translate_pdf.shared.pdf.utils.preview import render_pdf_preview

SENSITIVE_DETAIL = "private text from the document"
RED = (1.0, 0.0, 0.0)
BLUE = (0.0, 0.0, 1.0)


def _write_pdf(
    path: Path, *pages: tuple[float, float, tuple[float, float, float]]
) -> Path:
    """Write one page per width, height and fill colour."""
    with pymupdf.open() as document:
        for width, height, color in pages:
            page = document.new_page(width=width, height=height)
            page.draw_rect(page.rect, color=color, fill=color)
        path.write_bytes(document.tobytes())
    return path


def _decode(content: bytes) -> Image.Image:
    image = Image.open(BytesIO(content))
    image.load()
    assert image.format == "JPEG"
    return image


@pytest.mark.parametrize(("width", "height"), [(300, 600), (1200, 2400)])
def test_scales_a_page_to_the_preview_width(
    tmp_path: Path, width: float, height: float
) -> None:
    source = _write_pdf(tmp_path / "source.pdf", (width, height, RED))

    image = _decode(render_pdf_preview(source))

    assert image.size == (PDF_PREVIEW_WIDTH_PX, 2 * PDF_PREVIEW_WIDTH_PX)


def test_draws_only_the_first_page(tmp_path: Path) -> None:
    source = _write_pdf(tmp_path / "source.pdf", (300, 600, RED), (600, 300, BLUE))

    image = _decode(render_pdf_preview(source)).convert("RGB")

    assert image.size == (PDF_PREVIEW_WIDTH_PX, 2 * PDF_PREVIEW_WIDTH_PX)
    # JPEG is lossy, so compare the channels loosely.
    center = image.getpixel((image.width // 2, image.height // 2))
    assert isinstance(center, tuple)
    red, green, blue = center
    assert red > 240
    assert green < 15
    assert blue < 15


def test_limits_the_height_of_a_very_tall_page(tmp_path: Path) -> None:
    source = _write_pdf(tmp_path / "tall.pdf", (100, 1000, RED))

    image = _decode(render_pdf_preview(source))

    assert image.size == (PDF_PREVIEW_MAX_HEIGHT_PX // 10, PDF_PREVIEW_MAX_HEIGHT_PX)


def test_rejects_a_pdf_without_pages(tmp_path: Path, pdf_content: bytes) -> None:
    # PyMuPDF refuses to save an empty document, so edit the page count in the file.
    assert pdf_content.count(b"/Count 1") == 1
    source = tmp_path / "empty.pdf"
    source.write_bytes(pdf_content.replace(b"/Count 1", b"/Count 0"))

    with pytest.raises(PdfValidationError, match="^Input PDF has no pages$"):
        render_pdf_preview(source)


@pytest.mark.parametrize(
    "rect", [pymupdf.Rect(0, 0, 0, 100), pymupdf.Rect(0, 0, 100, 0)]
)
def test_rejects_a_page_without_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rect: pymupdf.Rect
) -> None:
    # MuPDF replaces an empty page box with Letter, so a file cannot reach this check.
    source = _write_pdf(tmp_path / "source.pdf", (300, 600, RED))
    monkeypatch.setattr(pymupdf.Page, "rect", rect)

    with pytest.raises(PdfValidationError, match="^Input PDF page has no size$"):
        render_pdf_preview(source)


@pytest.mark.parametrize("content", [b"", SENSITIVE_DETAIL.encode()])
def test_rejects_content_that_is_not_a_pdf(tmp_path: Path, content: bytes) -> None:
    source = tmp_path / "source.pdf"
    source.write_bytes(content)

    with pytest.raises(PdfValidationError, match="could not be drawn safely") as error:
        render_pdf_preview(source)

    assert SENSITIVE_DETAIL not in "".join(format_exception(error.value))


@pytest.mark.parametrize(
    "native_error",
    [
        pymupdf.mupdf.FzErrorFormat(SENSITIVE_DETAIL),
        RuntimeError(SENSITIVE_DETAIL),
        ValueError(SENSITIVE_DETAIL),
    ],
    ids=["mupdf", "runtime", "value"],
)
def test_drawing_failure_does_not_expose_document_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, native_error: Exception
) -> None:
    source = _write_pdf(tmp_path / "source.pdf", (300, 600, RED))

    def fail_to_draw(
        page: pymupdf.Page, *, matrix: pymupdf.Matrix, alpha: bool
    ) -> pymupdf.Pixmap:
        raise native_error

    monkeypatch.setattr(pymupdf.Page, "get_pixmap", fail_to_draw)

    with pytest.raises(PdfValidationError) as error:
        render_pdf_preview(source)

    assert str(error.value) == "Input PDF could not be drawn safely"
    assert error.value.__cause__ is None
    assert error.value.__suppress_context__
    assert SENSITIVE_DETAIL not in "".join(format_exception(error.value))
