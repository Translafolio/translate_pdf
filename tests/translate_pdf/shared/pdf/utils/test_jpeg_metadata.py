import struct
from io import BytesIO

import pytest
from PIL import Image, ImageCms

from translate_pdf.shared.pdf.utils.jpeg_metadata import strip_jpeg_metadata

GPS_TAG = 0x8825
ORIENTATION_TAG = 0x0112


def _photo(mode: str = "RGB", **options: object) -> bytes:
    exif = Image.Exif()
    exif[ORIENTATION_TAG] = 6
    exif[0x010F] = "Secret Camera"
    exif.get_ifd(GPS_TAG)[1] = "N"
    picture = Image.effect_noise((160, 120), 60).convert(mode)
    with BytesIO() as output:
        picture.save(
            output, format="JPEG", exif=exif, comment=b"Secret comment", **options
        )
        return output.getvalue()


def _pixels(content: bytes) -> bytes:
    with Image.open(BytesIO(content)) as picture:
        return picture.tobytes()


@pytest.mark.parametrize(
    ("mode", "options"),
    [
        ("RGB", {}),
        ("L", {}),
        ("CMYK", {}),
        ("RGB", {"progressive": True}),
        ("RGB", {"restart_marker_blocks": 2}),
    ],
)
def test_only_the_metadata_goes(mode: str, options: dict[str, object]) -> None:
    content = _photo(mode, **options)

    stripped = strip_jpeg_metadata(content)

    assert b"Secret" in content
    assert b"Secret" not in stripped
    assert b"Exif" not in stripped
    assert _pixels(stripped) == _pixels(content)


def test_the_color_profile_stays() -> None:
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()

    stripped = strip_jpeg_metadata(_photo(icc_profile=profile))

    with Image.open(BytesIO(stripped)) as picture:
        assert picture.info["icc_profile"] == profile


def test_further_pictures_in_the_file_are_left_out() -> None:
    content = _photo()

    assert strip_jpeg_metadata(content + content) == strip_jpeg_metadata(content)


def test_a_missing_end_is_added() -> None:
    stripped = strip_jpeg_metadata(_photo())

    assert strip_jpeg_metadata(stripped[:-2]) == stripped


def test_a_cut_segment_is_refused() -> None:
    with pytest.raises(struct.error):
        strip_jpeg_metadata(b"\xff\xd8\xff\xe1\x00")


def test_a_thumbnail_beside_the_color_data_goes() -> None:
    content = _photo()
    start = content.index(b"JFIF\0")
    small = b"Secret small picture".ljust(8 * 8 * 3)
    header = content[start : start + 12] + b"\x08\x08" + small
    with_thumbnail = (
        b"\xff\xd8\xff\xe0"
        + struct.pack(">H", len(header) + 2)
        + header
        + content[start + 14 :]
    )

    stripped = strip_jpeg_metadata(with_thumbnail)

    assert b"Secret" not in stripped
    assert stripped == strip_jpeg_metadata(content)
    assert _pixels(stripped) == _pixels(content)
