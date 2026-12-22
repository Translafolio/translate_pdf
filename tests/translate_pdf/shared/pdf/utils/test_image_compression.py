from collections.abc import Callable
from io import BytesIO

import pymupdf
import pytest
from PIL import Image, ImageChops, ImageDraw, ImageStat

from translate_pdf.shared.pdf.model.image_quality import ImageQuality
from translate_pdf.shared.pdf.utils.image_compression import compress_images

QUALITY = ImageQuality(dpi=100, jpeg_quality=60)
# The picture is shown in 360 x 480 points, so it has 200 dpi.
SIZE = (1000, 1333)
AREA = pymupdf.Rect(100, 100, 460, 580)


def _photo(mode: str = "RGB") -> Image.Image:
    """Draw soft colours with some noise, like a photo."""
    noise = Image.effect_noise(SIZE, 12)
    bands = [
        ImageChops.add(Image.linear_gradient("L").rotate(turn).resize(SIZE), noise, 2)
        for turn in (0, 90, 180)
    ]
    return Image.merge("RGB", bands).convert(mode)


def _encode(image: Image.Image, image_format: str) -> bytes:
    with BytesIO() as output:
        image.save(output, format=image_format, quality=95)
        return output.getvalue()


def _document(content: bytes, *areas: pymupdf.Rect) -> pymupdf.Document:
    """Show one picture on a yellow page for each area."""
    document = pymupdf.open()
    xref = 0
    for area in areas or (AREA,):
        page = document.new_page()
        page.draw_rect(page.rect, fill=(1, 1, 0))
        xref = page.insert_image(
            area, stream=None if xref else content, xref=xref, keep_proportion=False
        )
    return pymupdf.open("pdf", document.tobytes(garbage=3, deflate=True))


def _render(document: pymupdf.Document) -> Image.Image:
    pixmap = document[0].get_pixmap()
    return Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)


def _compress(document: pymupdf.Document) -> tuple[int, int, float]:
    """Return the new width, the saved bytes and the mean change of the page's look."""
    xref = document[0].get_images()[0][0]
    before, size = _render(document), len(document.xref_stream_raw(xref))
    compress_images(document, QUALITY)
    with pymupdf.open("pdf", document.tobytes(garbage=3, deflate=True)) as saved:
        change = ImageStat.Stat(ImageChops.difference(before, _render(saved)))
        width = saved[0].get_images()[0][2]
    return width, size - len(document.xref_stream_raw(xref)), max(change.mean)


@pytest.mark.parametrize("mode", ["RGB", "L"])
@pytest.mark.parametrize("image_format", ["JPEG", "PNG"])
def test_photos_get_smaller_and_look_the_same(mode: str, image_format: str) -> None:
    with _document(_encode(_photo(mode), image_format)) as document:
        width, saved_bytes, change = _compress(document)

    assert width == 500
    assert saved_bytes > 100_000
    assert change < 3


@pytest.mark.parametrize(
    ("image", "width"), [(_photo(), 500), (Image.new("RGB", SIZE, "red"), SIZE[0])]
)
def test_unpacked_pixels_only_become_a_jpeg_when_packing_them_is_not_better(
    image: Image.Image, width: int
) -> None:
    with _document(_encode(image, "PNG")) as document:
        xref = document[0].get_images()[0][0]
        document.update_stream(xref, image.tobytes(), compress=0)
        document.xref_set_key(xref, "DecodeParms", "null")
        assert document[0].get_images()[0][8] == ""

        assert _compress(document)[0] == width


def test_the_largest_display_of_a_picture_decides_its_pixels() -> None:
    small = pymupdf.Rect(0, 0, 36, 48)
    with _document(_encode(_photo(), "JPEG"), small, AREA, small) as document:
        assert _compress(document)[0] == 500


def test_pictures_close_to_the_wanted_density_keep_their_pixels() -> None:
    area = pymupdf.Rect(-10, 0, 600, 813)
    with _document(_encode(_photo(), "PNG"), area) as document:
        width, saved_bytes, _ = _compress(document)

    assert width == SIZE[0]
    assert saved_bytes > 0


def test_transparent_pictures_keep_their_shape() -> None:
    photo = _photo("RGBA")
    alpha = Image.new("L", SIZE, 0)
    ImageDraw.Draw(alpha).ellipse((100, 100, 900, 1200), fill=255)
    photo.putalpha(alpha)

    with _document(_encode(photo, "PNG")) as document:
        width, saved_bytes, change = _compress(document)
        assert _render(document).getpixel((110, 110)) == (255, 255, 0)

    assert width == 500
    assert saved_bytes > 0
    assert change < 3


def _scan() -> Image.Image:
    scan = Image.new("1", SIZE, 1)
    draw = ImageDraw.Draw(scan)
    for top in range(20, SIZE[1], 30):
        draw.text((20, top), "The quick brown fox jumps over the lazy dog " * 3, fill=0)
    return scan


def _make_color_transparent(document: pymupdf.Document, xref: int) -> None:
    document.xref_set_key(xref, "Mask", "[0 5 0 5 0 5]")


def _invert(document: pymupdf.Document, xref: int) -> None:
    document.xref_set_key(xref, "Decode", "[1 0 1 0 1 0]")


def _blend_with_mask(document: pymupdf.Document, xref: int) -> None:
    mask = document.get_new_xref()
    document.update_object(
        mask,
        "<</Type/XObject/Subtype/Image/Width 1/Height 1/BitsPerComponent 8"
        "/ColorSpace/DeviceGray/Matte[0 0 0]>>",
    )
    document.update_stream(mask, b"\xff")
    document.xref_set_key(xref, "SMask", f"{mask} 0 R")


def _claim_huge_size(document: pymupdf.Document, xref: int) -> None:
    for key in ("Width", "Height"):
        document.xref_set_key(xref, key, "20000")


@pytest.mark.parametrize(
    "change", [_make_color_transparent, _invert, _blend_with_mask, _claim_huge_size]
)
def test_pictures_that_would_be_damaged_stay_as_they_are(
    change: Callable[[pymupdf.Document, int], None],
) -> None:
    with _document(_encode(_photo(), "PNG")) as document:
        xref = document[0].get_images()[0][0]
        change(document, xref)
        with pymupdf.open("pdf", document.tobytes()) as source:
            before = source.xref_stream_raw(xref)
            compress_images(source, QUALITY)
            assert source.xref_stream_raw(xref) == before


@pytest.mark.parametrize("image", [_scan(), _photo("CMYK")], ids=["scan", "cmyk"])
def test_scans_and_cmyk_pictures_stay_exact(image: Image.Image) -> None:
    content = _encode(image, "PNG" if image.mode == "1" else "JPEG")
    with _document(content) as document:
        assert _compress(document) == (SIZE[0], 0, 0.0)


def test_an_identity_decode_array_is_no_obstacle() -> None:
    with _document(_encode(_photo(), "JPEG")) as document:
        document.xref_set_key(
            document[0].get_images()[0][0], "Decode", "[0 1 0 1 0 1]"
        )
        assert _compress(document)[0] == 500


def test_a_picture_that_would_not_get_smaller_stays_as_it_is() -> None:
    # A single colour takes a few bytes in a PNG, and more in a JPEG.
    with _document(_encode(Image.new("RGB", SIZE, "red"), "PNG")) as document:
        assert _compress(document) == (SIZE[0], 0, 0.0)


def test_a_picture_that_no_page_shows_stays_as_it_is() -> None:
    with _document(_encode(_photo(), "JPEG")) as document:
        xref = document[0].get_images()[0][0]
        before = document.xref_stream_raw(xref)
        for contents in document[0].get_contents():
            document.update_stream(contents, b" ")

        compress_images(document, QUALITY)

        assert document.xref_stream_raw(xref) == before


def test_a_picture_with_unexpected_channels_stays_as_it_is() -> None:
    with _document(_encode(_photo("CMYK"), "JPEG")) as document:
        # Without the array, only the channels tell that this isn't an RGB picture.
        document.xref_set_key(document[0].get_images()[0][0], "Decode", "null")
        assert _compress(document) == (SIZE[0], 0, 0.0)


def _cut_off(document: pymupdf.Document, xref: int) -> None:
    content = document.xref_stream_raw(xref)
    document.update_stream(xref, content[: len(content) // 2], compress=0)
    document.xref_set_key(xref, "Filter", "/DCTDecode")


def _break_encoding(document: pymupdf.Document, xref: int) -> None:
    document.xref_set_key(xref, "Filter", "/FlateDecode")
    document.xref_set_key(xref, "DecodeParms", "<</Predictor 15/Colors 99>>")


@pytest.mark.parametrize("damage", [_cut_off, _break_encoding])
def test_a_damaged_picture_does_not_stop_the_others(
    damage: Callable[[pymupdf.Document, int], None],
) -> None:
    with _document(_encode(_photo(), "JPEG")) as document:
        damaged = document[0].get_images()[0][0]
        document[0].insert_image(
            (0, 600, 100, 700), stream=_encode(_photo("L"), "JPEG")
        )
        damage(document, damaged)
        before = document.xref_stream_raw(damaged)

        compress_images(document, QUALITY)

        widths = {entry[0]: entry[2] for entry in document[0].get_images()}
        assert widths.pop(damaged) == SIZE[0]
        assert list(widths.values()) == [500]
        assert document.xref_stream_raw(damaged) == before
