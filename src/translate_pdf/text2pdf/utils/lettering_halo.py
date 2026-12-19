"""Draw an outline around new lettering that stands on artwork."""

from collections.abc import Callable

import cv2
import numpy as np
import pymupdf
from numpy.typing import NDArray

from ..model.constant import (
    HALO_DETAIL_CONTRAST,
    HALO_MAXIMUM_PLAIN_DETAIL,
    HALO_MAXIMUM_WIDTH,
    HALO_MINIMUM_TEXT_CONTRAST,
    HALO_MINIMUM_WIDTH,
    HALO_PAPER_PERCENTILE,
    HALO_PIXELS_PER_POINT,
    HALO_WIDTH_RATIO,
)


def draw_lettering_halo(
    page: pymupdf.Page, area: pymupdf.Rect, write: Callable[[pymupdf.Page], float]
) -> None:
    """Put an outline in the tone of the paper where ``write`` will put its text.

    ``write`` draws on the page it is given and returns the size of the text. Plain
    paper that sets the text off, as in a speech bubble, stays as it is.
    """
    matrix = pymupdf.Matrix(HALO_PIXELS_PER_POINT, HALO_PIXELS_PER_POINT)
    with pymupdf.open() as scratch:
        sheet = scratch.new_page(width=page.rect.width, height=page.rect.height)
        size = write(sheet)
        width = min(HALO_MAXIMUM_WIDTH, max(HALO_MINIMUM_WIDTH, size * HALO_WIDTH_RATIO))
        # Letters and their outline may reach a little past the box of the text.
        margin = width + size / 2
        clip = (area + (-margin, -margin, margin, margin)) & page.rect
        letters = sheet.get_pixmap(matrix=matrix, clip=clip, alpha=True)
        pixels = _samples(letters)
    opacity = pixels[:, :, 3]
    if not opacity.any():
        return
    # Samples are premultiplied, so the solid letters tell the color of the text.
    dark = float(pixels[opacity > 250][:, :3].mean()) < 128 if (opacity > 250).any() else True
    halo = _outline(opacity, width)
    below = _samples(
        page.get_pixmap(
            matrix=matrix, clip=clip, colorspace=pymupdf.csRGB, alpha=False, annots=False
        )
    )
    covered = below[halo > 0]
    paper = _paper_tone(covered, dark=dark)
    usual = float(np.median(covered.mean(axis=1)))
    if abs(usual - (0 if dark else 255)) < HALO_MINIMUM_TEXT_CONTRAST:
        paper = np.full(3, 255 if dark else 0, dtype=np.uint8)
    contrast = np.abs(covered.astype(np.int16) - paper.astype(np.int16)).max(axis=1)
    if float((contrast > HALO_DETAIL_CONTRAST).mean()) <= HALO_MAXIMUM_PLAIN_DETAIL:
        return
    image = np.empty((*halo.shape, 4), dtype=np.uint8)
    image[:, :, :3] = paper[::-1]
    image[:, :, 3] = halo
    encoded, png = cv2.imencode(".png", image)
    if not encoded:
        raise RuntimeError("Could not encode the outline of the lettering")
    place = pymupdf.Rect(letters.irect) / matrix
    page.insert_image(place, stream=png.tobytes(), keep_proportion=False, overlay=True)


def _outline(opacity: NDArray[np.uint8], width: float) -> NDArray[np.uint8]:
    size = 2 * round(width * HALO_PIXELS_PER_POINT) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    grown = cv2.dilate(opacity, kernel)
    # A soft edge blends into screentone better than a cut one.
    return np.asarray(cv2.GaussianBlur(grown, (0, 0), HALO_PIXELS_PER_POINT / 4), np.uint8)


def _paper_tone(pixels: NDArray[np.uint8], *, dark: bool) -> NDArray[np.uint8]:
    """Return the usual tone among the pixels that contrast most with the text."""
    tones = pixels.mean(axis=1)
    position = HALO_PAPER_PERCENTILE if dark else 100 - HALO_PAPER_PERCENTILE
    limit = np.percentile(tones, position)
    chosen = tones >= limit if dark else tones <= limit
    return np.asarray(np.median(pixels[chosen], axis=0), dtype=np.uint8)


def _samples(pixmap: pymupdf.Pixmap) -> NDArray[np.uint8]:
    # Copy, since the pixmap owns the sample memory and is freed on return.
    return (
        np.frombuffer(pixmap.samples_mv, dtype=np.uint8)
        .reshape(pixmap.height, pixmap.width, pixmap.n)
        .copy()
    )
