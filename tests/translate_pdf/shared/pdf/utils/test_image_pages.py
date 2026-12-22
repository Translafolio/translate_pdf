import struct
import zlib
from io import BytesIO
from pathlib import Path

import pymupdf
import pytest
from PIL import Image, ImageDraw

from translate_pdf.shared.pdf.model.image_page_layout import (
    ImagePageLayout,
    PageMargin,
    PageSize,
)
from translate_pdf.shared.pdf.model.image_validation_error import ImageValidationError
from translate_pdf.shared.pdf.model.page_image import PageImage
from translate_pdf.shared.pdf.model.pdf_validation_error import PdfValidationError
from translate_pdf.shared.pdf.utils import image_pages
from translate_pdf.shared.pdf.utils.image_pages import images_to_pdf
from translate_pdf.shared.pdf.utils.validation import validate_pdf

LETTER = ImagePageLayout(PageSize.LETTER, landscape=False, margin=PageMargin.NONE)
COLORS = {"red": (255, 0, 0), "green": (0, 128, 0), "blue": (0, 0, 255)}
# The colour of each quarter, by rows, in a picture that is twice as wide as high.
QUARTERS = ("red", "green", "blue", "black")
EXIF_ORIENTATION_TAG = 0x0112
TURNS = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}


def _picture() -> Image.Image:
    picture = Image.new("RGB", (400, 200))
    draw = ImageDraw.Draw(picture)
    for index, color in enumerate(QUARTERS):
        left, top = index % 2 * 200, index // 2 * 100
        draw.rectangle((left, top, left + 199, top + 99), fill=color)
    return picture


def _save(path: Path, image: Image.Image, image_format: str, **options: object) -> Path:
    image.save(path, format=image_format, **options)
    return path


def _render(path: Path, index: int = 0) -> Image.Image:
    """Draw a page with one pixel for each point."""
    assert validate_pdf(path) > index
    with pymupdf.open(path) as document:
        pixmap = document[index].get_pixmap()
        return Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)


def _is_close(actual: object, expected: tuple[int, ...], tolerance: int = 6) -> bool:
    assert isinstance(actual, tuple)
    return all(
        abs(one - other) <= tolerance
        for one, other in zip(actual, expected, strict=True)
    )


def _content_box(page: Image.Image) -> tuple[int, int, int, int] | None:
    """Find the area that isn't white."""
    return page.convert("L").point(lambda value: 255 if value < 200 else 0).getbbox()


@pytest.mark.parametrize(
    ("size", "landscape", "margin", "page", "box"),
    [
        (PageSize.LETTER, False, PageMargin.NONE, (612, 792), (0, 243, 612, 549)),
        (PageSize.LEGAL, False, PageMargin.SMALL, (612, 1008), (31, 366, 581, 642)),
        (PageSize.LETTER, True, PageMargin.LARGE, (792, 612), (79, 148, 713, 464)),
        (PageSize.A4, False, PageMargin.LARGE, (596, 842), (60, 302, 536, 540)),
    ],
)
def test_pictures_fill_the_area_inside_the_margins(
    tmp_path: Path,
    size: PageSize,
    landscape: bool,
    margin: PageMargin,
    page: tuple[int, int],
    box: tuple[int, int, int, int],
) -> None:
    picture = _save(tmp_path / "picture", Image.new("RGB", (400, 200)), "PNG")
    layout = ImagePageLayout(size, landscape=landscape, margin=margin)

    assert images_to_pdf([PageImage(picture)], layout, tmp_path / "new.pdf") == 1

    drawn = _render(tmp_path / "new.pdf")
    assert drawn.size == page
    content = _content_box(drawn)
    assert content is not None
    assert all(
        abs(actual - wanted) <= 1 for actual, wanted in zip(content, box, strict=True)
    )


def test_high_pictures_are_limited_by_the_same_margin(tmp_path: Path) -> None:
    picture = _save(tmp_path / "picture", Image.new("RGB", (100, 1000)), "PNG")
    layout = ImagePageLayout(PageSize.LETTER, landscape=False, margin=PageMargin.LARGE)

    images_to_pdf([PageImage(picture)], layout, tmp_path / "new.pdf")

    content = _content_box(_render(tmp_path / "new.pdf"))
    assert content is not None
    # The margin is a tenth of the width at the top and bottom, too.
    assert content[1] in (61, 62)
    assert content[3] in (730, 731)


@pytest.mark.parametrize("image_format", ["PNG", "JPEG", "WEBP"])
@pytest.mark.parametrize("orientation", range(1, 9))
@pytest.mark.parametrize("quarter_turns", [0, 1, 6])
def test_pictures_are_turned_like_the_camera_and_then_the_user_wanted(
    tmp_path: Path, image_format: str, orientation: int, quarter_turns: int
) -> None:
    exif = Image.Exif()
    exif[EXIF_ORIENTATION_TAG] = orientation
    picture = _save(tmp_path / "picture", _picture(), image_format, exif=exif)

    images_to_pdf([PageImage(picture, quarter_turns)], LETTER, tmp_path / "new.pdf")

    expected = _picture()
    if orientation in TURNS:
        expected = expected.transpose(TURNS[orientation])
    expected = expected.rotate(-90 * quarter_turns, expand=True)
    drawn = _render(tmp_path / "new.pdf")
    content = _content_box(drawn)
    assert content is not None
    left, top, right, bottom = content
    assert (right - left > bottom - top) == (expected.width > expected.height)
    for across in (0.25, 0.75):
        for down in (0.25, 0.75):
            wanted = expected.getpixel(
                (int(expected.width * across), int(expected.height * down))
            )
            assert isinstance(wanted, tuple)
            actual = drawn.getpixel(
                (int(left + (right - left) * across), int(top + (bottom - top) * down))
            )
            assert _is_close(actual, wanted)


def test_pages_follow_the_order_of_the_pictures(tmp_path: Path) -> None:
    images = [
        PageImage(_save(tmp_path / name, Image.new("RGB", (50, 50), name), "PNG"))
        for name in COLORS
    ]

    assert images_to_pdf(images, LETTER, tmp_path / "new.pdf") == 3

    for index, color in enumerate(COLORS.values()):
        assert _render(tmp_path / "new.pdf", index).getpixel((306, 396)) == color


@pytest.mark.parametrize("mode", ["RGB", "L", "CMYK"])
def test_jpegs_are_embedded_without_encoding_them_again(
    tmp_path: Path, mode: str
) -> None:
    color = Image.new("RGB", (400, 400), (200, 60, 90)).convert(mode)
    picture = _save(tmp_path / "picture", color, "JPEG")

    images_to_pdf([PageImage(picture, 1)], LETTER, tmp_path / "new.pdf")

    with pymupdf.open(tmp_path / "new.pdf") as document:
        xref = document[0].get_images()[0][0]
        assert document.xref_stream_raw(xref) == picture.read_bytes()
    drawn = _render(tmp_path / "new.pdf").getpixel((306, 396))
    wanted = color.convert("RGB").getpixel((0, 0))
    assert isinstance(wanted, tuple)
    # Viewers convert CMYK with colour profiles, so it only looks alike.
    assert _is_close(drawn, wanted, tolerance=45 if mode == "CMYK" else 3)


@pytest.mark.parametrize(
    ("mode", "image_format"),
    [("RGBA", "PNG"), ("RGBA", "WEBP"), ("LA", "PNG"), ("P", "PNG")],
)
def test_transparent_parts_become_white(
    tmp_path: Path, mode: str, image_format: str
) -> None:
    image = Image.new("RGBA", (400, 400), (0, 0, 0, 0))
    ImageDraw.Draw(image).rectangle((0, 0, 199, 399), fill=(0, 0, 0, 255))
    picture = _save(tmp_path / "picture", image.convert(mode), image_format)

    images_to_pdf([PageImage(picture)], LETTER, tmp_path / "new.pdf")

    drawn = _render(tmp_path / "new.pdf")
    assert _is_close(drawn.getpixel((150, 396)), (0, 0, 0))
    assert _is_close(drawn.getpixel((450, 396)), (255, 255, 255))
    with pymupdf.open(tmp_path / "new.pdf") as document:
        # The picture itself is opaque, without a mask.
        assert document[0].get_images()[0][1] == 0


@pytest.mark.parametrize("mode", ["1", "L", "P"])
def test_other_picture_modes_keep_their_colors(tmp_path: Path, mode: str) -> None:
    image = Image.new("RGB", (400, 400), "white")
    ImageDraw.Draw(image).rectangle((0, 0, 199, 399), fill="black")
    picture = _save(tmp_path / "picture", image.convert(mode), "PNG")

    images_to_pdf([PageImage(picture)], LETTER, tmp_path / "new.pdf")

    drawn = _render(tmp_path / "new.pdf")
    assert drawn.getpixel((150, 396)) == (0, 0, 0)
    assert drawn.getpixel((450, 396)) == (255, 255, 255)


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    checksum = struct.pack(">I", zlib.crc32(kind + data))
    return struct.pack(">I", len(data)) + kind + data + checksum


def _write_16_bit_png(path: Path, color_type: int, channels: int) -> Path:
    """Write a gray picture, which Pillow can't do for every colour type."""
    row = b"\0" + struct.pack(">H", 0x8000) * (100 * channels)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", 100, 100, 16, color_type, 0, 0, 0))
        + _png_chunk(b"IDAT", zlib.compress(row * 100))
        + _png_chunk(b"IEND", b"")
    )
    return path


@pytest.mark.parametrize(("color_type", "channels"), [(0, 1), (2, 3)])
def test_16_bit_pictures_keep_their_brightness(
    tmp_path: Path, color_type: int, channels: int
) -> None:
    picture = _write_16_bit_png(tmp_path / "picture", color_type, channels)

    images_to_pdf([PageImage(picture)], LETTER, tmp_path / "new.pdf")

    drawn = _render(tmp_path / "new.pdf").getpixel((306, 396))
    assert _is_close(drawn, (128, 128, 128), tolerance=1)


@pytest.mark.parametrize("image_format", ["PNG", "WEBP"])
def test_animations_use_their_first_frame(tmp_path: Path, image_format: str) -> None:
    red, blue = (Image.new("RGB", (100, 100), color) for color in ("red", "blue"))
    picture = _save(
        tmp_path / "picture", red, image_format, save_all=True, append_images=[blue]
    )

    assert images_to_pdf([PageImage(picture)], LETTER, tmp_path / "new.pdf") == 1

    drawn = _render(tmp_path / "new.pdf").getpixel((306, 396))
    assert _is_close(drawn, COLORS["red"])


def _encode(image: Image.Image, image_format: str) -> bytes:
    with BytesIO() as output:
        image.save(output, format=image_format)
        return output.getvalue()


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"private text",
        _encode(_picture(), "GIF"),
        _encode(_picture(), "PNG")[:200],
        _encode(_picture(), "JPEG")[:1200],
        _encode(_picture(), "WEBP")[:100],
    ],
    ids=["empty", "text", "gif", "cut png", "cut jpeg", "cut webp"],
)
def test_unusable_pictures_are_refused(tmp_path: Path, content: bytes) -> None:
    picture = tmp_path / "private.png"
    picture.write_bytes(content)

    with pytest.raises(ImageValidationError) as error:
        images_to_pdf([PageImage(picture)], LETTER, tmp_path / "new.pdf")

    assert str(error.value) == "The picture could not be read safely"
    assert error.value.__suppress_context__
    assert not (tmp_path / "new.pdf").exists()


def test_too_many_pixels_are_refused_before_decoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    picture = _save(tmp_path / "picture", _picture(), "PNG")
    monkeypatch.setattr(image_pages, "MAX_IMAGE_PIXELS", 400 * 200 - 1)

    def fail(image: Image.Image) -> bytes:
        raise AssertionError("The picture was decoded")

    monkeypatch.setattr(image_pages, "_encode_picture", fail)

    with pytest.raises(ImageValidationError, match="too many pixels$"):
        images_to_pdf([PageImage(picture)], LETTER, tmp_path / "new.pdf")


def test_huge_files_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    picture = _save(tmp_path / "picture", _picture(), "PNG")
    monkeypatch.setattr(image_pages, "MAX_PDF_SIZE_BYTES", 10)

    with pytest.raises(ImageValidationError, match="file is too large$"):
        images_to_pdf([PageImage(picture)], LETTER, tmp_path / "new.pdf")


def test_the_number_of_pictures_is_limited(tmp_path: Path) -> None:
    image = PageImage(tmp_path / "picture")

    with pytest.raises(ImageValidationError, match="At least one"):
        images_to_pdf([], LETTER, tmp_path / "new.pdf")
    with pytest.raises(PdfValidationError, match="1500 page limit$"):
        images_to_pdf([image] * 1501, LETTER, tmp_path / "new.pdf")


@pytest.mark.parametrize("image_format", ["JPEG", "PNG", "WEBP"])
def test_what_the_camera_wrote_is_left_out(tmp_path: Path, image_format: str) -> None:
    exif = Image.Exif()
    exif[0x010F] = "Secret Camera"
    picture = _save(tmp_path / "picture", _picture(), image_format, exif=exif)
    assert b"Secret Camera" in picture.read_bytes()

    images_to_pdf([PageImage(picture)], LETTER, tmp_path / "new.pdf")

    with pymupdf.open(tmp_path / "new.pdf") as document:
        for xref in range(1, document.xref_length()):
            if document.xref_is_stream(xref):
                assert b"Secret Camera" not in document.xref_stream_raw(xref)
                assert b"Secret Camera" not in document.xref_stream(xref)


def test_the_size_is_limited_while_pictures_are_added(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    noise = [
        _save(tmp_path / f"{seed}.png", Image.effect_noise((200, 200), 60 + seed), "PNG")
        for seed in range(3)
    ]
    monkeypatch.setattr(image_pages, "MAX_PDF_SIZE_BYTES", 90_000)
    read: list[Path] = []
    original = image_pages._read_picture
    monkeypatch.setattr(
        image_pages, "_read_picture", lambda path: read.append(path) or original(path)
    )

    # The same picture is only stored once.
    assert images_to_pdf([PageImage(noise[0])] * 5, LETTER, tmp_path / "same.pdf") == 5
    read.clear()
    with pytest.raises(PdfValidationError, match="size limit$"):
        images_to_pdf([PageImage(path) for path in noise * 2], LETTER, tmp_path / "all.pdf")

    assert read == noise
    assert not (tmp_path / "all.pdf").exists()


def test_pixels_are_packed_when_a_picture_is_added(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _save(tmp_path / "plain.png", Image.new("RGB", (1000, 1000), "red"), "PNG")
    monkeypatch.setattr(image_pages, "MAX_PDF_SIZE_BYTES", 100_000)

    assert images_to_pdf([PageImage(path)], LETTER, tmp_path / "new.pdf") == 1

    assert _is_close(_render(tmp_path / "new.pdf").getpixel((300, 400)), COLORS["red"])
