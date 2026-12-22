"""Turn pictures into the pages of a PDF."""

import struct
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path

import pymupdf
from PIL import Image

from ..model.constant import (
    CLOCKWISE_QUARTER_TURN_MATRIX,
    EXIF_ORIENTATION_MATRICES,
    EXIF_ORIENTATION_TAG,
    MAX_IMAGE_PIXELS,
    MAX_PDF_SIZE_BYTES,
    MAX_PDF_SIZE_MIB,
    PAGE_IMAGE_FORMATS,
    PAGE_IMAGE_JPEG_QUALITY,
    PAGE_IMAGE_JPEG_SUBSAMPLING,
    PAGE_IMAGE_PNG_COMPRESSION,
    PAGE_MARGIN_RATIOS,
    PAGE_SIZE_POINTS,
)
from ..model.image_page_layout import ImagePageLayout
from ..model.image_validation_error import ImageValidationError
from ..model.page_image import PageImage
from ..model.pdf_validation_error import PdfValidationError
from .jpeg_metadata import strip_jpeg_metadata
from .pdf_file import check_page_limit, safe_pdf_errors, write_pdf


def images_to_pdf(
    images: Sequence[PageImage], layout: ImagePageLayout, destination: Path
) -> int:
    """Write one page per picture and return the page count.

    Pictures are PNG, JPEG or WebP, whatever their file name says. Each is turned as its
    camera stored it and then by its own quarter turns, fills the page inside the margins
    and is centered. Transparent parts become white. What a camera wrote about a photo,
    such as its place, is left out.

    Raises:
        ImageValidationError: If a picture is damaged, too large or of another format.
        PdfValidationError: If the PDF would be too large.
    """
    if not images:
        raise ImageValidationError("At least one picture is needed")
    check_page_limit(len(images))
    width, height = PAGE_SIZE_POINTS[layout.page_size]
    if layout.landscape:
        width, height = height, width
    margin = width * PAGE_MARGIN_RATIOS[layout.margin]
    area = pymupdf.Rect(margin, margin, width - margin, height - margin)
    # A picture that is used again is only stored once.
    sizes: dict[int, int] = {}
    with pymupdf.open() as document:
        for image in images:
            with _safe_picture_errors():
                page = document.new_page(width=width, height=height)
                xref = _draw_picture(page, area, image)
                sizes[xref] = len(document.xref_stream_raw(xref))
            if sum(sizes.values()) > MAX_PDF_SIZE_BYTES:
                raise PdfValidationError(
                    f"The new PDF would exceed the {MAX_PDF_SIZE_MIB} MiB size limit"
                )
        with safe_pdf_errors():
            return write_pdf(document, destination)


@contextmanager
def _safe_picture_errors() -> Iterator[None]:
    """Turn every error about a picture into one with a fixed reason."""
    try:
        yield
    except ImageValidationError:
        raise
    except (
        ArithmeticError,
        AttributeError,
        EOFError,
        LookupError,
        OSError,
        RuntimeError,
        SyntaxError,
        TypeError,
        ValueError,
        struct.error,
        Image.DecompressionBombError,
        pymupdf.mupdf.FzErrorBase,
    ):
        # Damaged pictures surface as many error types, whose messages can contain names
        # or data; expose only a fixed reason.
        raise ImageValidationError("The picture could not be read safely") from None


def _draw_picture(page: pymupdf.Page, area: pymupdf.Rect, image: PageImage) -> int:
    """Draw a picture centered in ``area``, turning it without touching its pixels.

    Return the number of the picture's object.
    """
    content, (width, height), turns = _read_picture(image.path)
    for _ in range(image.quarter_turns % 4):
        turns *= pymupdf.Matrix(*CLOCKWISE_QUARTER_TURN_MATRIX)
    if turns.a == 0:
        width, height = height, width
    scale = min(area.width / width, area.height / height)
    shown_width, shown_height = width * scale, height * scale
    # Margins are alike at the top and bottom, so PDF's upward axis changes nothing.
    placement = turns * pymupdf.Matrix(
        shown_width,
        0,
        0,
        shown_height,
        area.x0 + (area.width - shown_width) / 2,
        area.y0 + (area.height - shown_height) / 2,
    )
    page.insert_image(page.rect, stream=content)
    # insert_image can't mirror, so replace its drawing instructions.
    xref, name = page.get_images()[0][0], page.get_images()[0][7]
    numbers = " ".join(f"{value:.5f}" for value in placement)
    page.parent.update_stream(
        page.get_contents()[0], f"q {numbers} cm /{name} Do Q".encode()
    )
    if page.parent.xref_get_key(xref, "Filter")[0] == "null":
        # Pixels are only packed when the PDF is saved, and many pictures fill the memory.
        page.parent.update_stream(xref, page.parent.xref_stream_raw(xref))
    return int(xref)


def _read_picture(path: Path) -> tuple[bytes, tuple[int, int], pymupdf.Matrix]:
    """Return bytes that a PDF can embed, the stored size and the camera's orientation."""
    if path.stat().st_size > MAX_PDF_SIZE_BYTES:
        raise ImageValidationError("The picture file is too large")
    content = path.read_bytes()
    with Image.open(BytesIO(content), formats=PAGE_IMAGE_FORMATS) as image:
        size = image.size
        # Opening only reads the header, so this comes before any pixel is decoded.
        if size[0] * size[1] > MAX_IMAGE_PIXELS:
            raise ImageValidationError("The picture has too many pixels")
        orientation = image.getexif().get(EXIF_ORIENTATION_TAG, 1)
        turns = pymupdf.Matrix(
            *EXIF_ORIENTATION_MATRICES.get(orientation, EXIF_ORIENTATION_MATRICES[1])
        )
        if image.format in ("JPEG", "MPO"):
            # Decode a small version, only to find out whether the data is complete.
            image.draft(None, (size[0] // 8, size[1] // 8))
            image.load()
            return strip_jpeg_metadata(content), size, turns
        return _encode_picture(image), size, turns


def _encode_picture(image: Image.Image) -> bytes:
    """Encode the first frame of a PNG or WebP as an opaque picture with 8-bit channels."""
    picture = image
    if picture.mode.startswith("I"):
        # Converting 16-bit gray directly would turn all but the darkest pixels white.
        picture = picture.point(lambda value: value / 256).convert("L")
    elif picture.has_transparency_data:
        layer = picture.convert("RGBA")
        picture = Image.new("RGB", layer.size, "white")
        picture.paste(layer, mask=layer)
    elif picture.mode not in ("1", "L", "RGB"):
        picture = picture.convert("RGB")
    with BytesIO() as output:
        if image.format == "WEBP":
            # Most WebP pictures are photos, which are many times larger without loss.
            picture.save(
                output,
                format="JPEG",
                quality=PAGE_IMAGE_JPEG_QUALITY,
                subsampling=PAGE_IMAGE_JPEG_SUBSAMPLING,
            )
        else:
            picture.save(
                output, format="PNG", compress_level=PAGE_IMAGE_PNG_COMPRESSION
            )
        return output.getvalue()
