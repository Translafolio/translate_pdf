import zlib
from io import BytesIO
from math import hypot

import pymupdf
from PIL import Image

from ..model.constant import (
    COMPRESSIBLE_IMAGE_COLOR_SPACES,
    COMPRESSIBLE_IMAGE_FILTERS,
    IMAGE_DOWNSAMPLE_TOLERANCE,
    IMAGE_MAX_COMPRESSED_RATIO,
    IMAGE_REDUCING_GAP,
    MAX_IMAGE_PIXELS,
    PDF_POINTS_PER_INCH,
)
from ..model.image_quality import ImageQuality
from ..model.pdf_image import PdfImage
from ..model.pdf_validation_error import PdfValidationError
from .pdf_file import safe_pdf_errors


def compress_images(document: pymupdf.Document, quality: ImageQuality) -> None:
    """Store the pictures of ``document`` with fewer pixels and as smaller JPEGs.

    ``Document.rewrite_images`` isn't used because it garbles gray and CMYK JPEGs.
    """
    for image in _shown_images(document):
        if not _is_compressible(document, image):
            continue
        try:
            with safe_pdf_errors():
                _compress_image(document, image, quality)
        except PdfValidationError:
            # A damaged picture stays as it is; the rest of the PDF is still useful.
            continue


def _shown_images(document: pymupdf.Document) -> list[PdfImage]:
    """List every picture once, with the largest size in points that a page shows it in."""
    images: dict[int, PdfImage] = {}
    for index in range(document.page_count):
        page = document[index]
        # Pages report shown pictures without their object, so match them by pixel size.
        shown: dict[tuple[int, int], tuple[float, float]] = {}
        for info in page.get_image_info():
            a, b, c, d, _, _ = info["transform"]
            size = info["width"], info["height"]
            width, height = shown.get(size, (0.0, 0.0))
            shown[size] = max(width, hypot(a, b)), max(height, hypot(c, d))
        for entry in page.get_images(full=True):
            xref, mask_xref, width, height, bits, color_space, _, _, name_filter, _ = entry
            if (width, height) not in shown:
                continue
            shown_width, shown_height = shown[width, height]
            known = images.get(xref)
            if known is not None:
                shown_width = max(shown_width, known.shown_width)
                shown_height = max(shown_height, known.shown_height)
            images[xref] = PdfImage(
                xref=xref,
                mask_xref=mask_xref,
                width=width,
                height=height,
                bits=bits,
                color_space=color_space,
                filter_name=name_filter,
                shown_width=shown_width,
                shown_height=shown_height,
            )
    return list(images.values())


def _is_compressible(document: pymupdf.Document, image: PdfImage) -> bool:
    """Tell whether a JPEG can stand in for the picture without changing its look."""
    if (
        image.bits != 8
        or image.filter_name not in COMPRESSIBLE_IMAGE_FILTERS
        or image.color_space not in COMPRESSIBLE_IMAGE_COLOR_SPACES
        or not 0 < image.width * image.height <= MAX_IMAGE_PIXELS
        or not image.shown_width * image.shown_height > 0
    ):
        return False
    # JPEG changes colours slightly, so a transparent colour would no longer match.
    if document.xref_get_key(image.xref, "Mask")[0] == "array":
        return False
    # Pictures blended with their mask beforehand need both in the same size.
    if image.mask_xref and document.xref_get_key(image.mask_xref, "Matte")[0] != "null":
        return False
    decode_kind, decode = document.xref_get_key(image.xref, "Decode")
    return decode_kind == "null" or set(decode.strip("[]").split()[::2]) == {"0"}


def _compress_image(
    document: pymupdf.Document, image: PdfImage, quality: ImageQuality
) -> None:
    pymupdf.TOOLS.reset_mupdf_warnings()
    pixmap = pymupdf.Pixmap(document, image.xref)
    if pixmap.alpha or pixmap.n not in (1, 3):
        return
    if pymupdf.TOOLS.mupdf_warnings():
        # Parts of the picture are missing here, though another program may read them.
        return
    picture = Image.frombuffer(
        "L" if pixmap.n == 1 else "RGB",
        (pixmap.width, pixmap.height),
        pixmap.samples_mv,
    )
    dpi = PDF_POINTS_PER_INCH * min(
        image.width / image.shown_width, image.height / image.shown_height
    )
    if dpi > quality.dpi * IMAGE_DOWNSAMPLE_TOLERANCE:
        scale = quality.dpi / dpi
        picture = picture.resize(
            (
                max(1, round(picture.width * scale)),
                max(1, round(picture.height * scale)),
            ),
            Image.Resampling.LANCZOS,
            reducing_gap=IMAGE_REDUCING_GAP,
        )
    with BytesIO() as output:
        picture.save(output, format="JPEG", quality=quality.jpeg_quality)
        content = output.getvalue()
    stored = document.xref_stream_raw(image.xref)
    if not image.filter_name:
        # Saving the PDF packs such pixels without loss.
        stored = zlib.compress(stored)
    if len(content) > len(stored) * IMAGE_MAX_COMPRESSED_RATIO:
        return
    document.update_stream(image.xref, content, compress=0)
    for key, value in (
        ("Filter", "/DCTDecode"),
        ("DecodeParms", "null"),
        ("Width", str(picture.width)),
        ("Height", str(picture.height)),
    ):
        document.xref_set_key(image.xref, key, value)
