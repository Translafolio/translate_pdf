from collections.abc import Callable

import cv2
import numpy as np
import pymupdf
import pytest

from translate_pdf.text2pdf.utils import lettering_halo
from translate_pdf.text2pdf.utils.lettering_halo import draw_lettering_halo

AREA = pymupdf.Rect(20, 40, 180, 100)
FONT_SIZE = 30.0


def _page(
    background: tuple[float, float, float], stripe: tuple[float, float, float] | None
) -> pymupdf.Page:
    page = pymupdf.open().new_page(width=200, height=140)
    page.draw_rect(page.rect, color=None, fill=background)
    if stripe is not None:
        for x in range(0, 200, 4):
            page.draw_rect(pymupdf.Rect(x, 0, x + 2, 140), color=None, fill=stripe)
    return page


def _writer(color: tuple[float, float, float]) -> Callable[[pymupdf.Page], float]:
    def write(sheet: pymupdf.Page) -> float:
        sheet.insert_text((30, 80), "HELLO", fontsize=FONT_SIZE, color=color)
        return FONT_SIZE

    return write


def _brightness(page: pymupdf.Page) -> float:
    pixmap = page.get_pixmap(clip=AREA, colorspace=pymupdf.csGRAY, alpha=False)
    return float(np.frombuffer(pixmap.samples, dtype=np.uint8).mean())


def _solid_outline(page: pymupdf.Page) -> np.ndarray:
    """Return the colors of the fully opaque pixels of the outline image."""
    (image,) = page.get_images()
    info = page.parent.extract_image(image[0])
    color = cv2.imdecode(np.frombuffer(info["image"], np.uint8), cv2.IMREAD_COLOR)
    mask = page.parent.extract_image(info["smask"])["image"]
    alpha = cv2.imdecode(np.frombuffer(mask, np.uint8), cv2.IMREAD_GRAYSCALE)
    return color[alpha > 250]


def test_a_writer_that_draws_nothing_leaves_the_page_alone() -> None:
    page = _page((1, 1, 1), (0, 0, 0))

    draw_lettering_halo(page, AREA, lambda sheet: FONT_SIZE)

    assert page.get_images() == []


def test_plain_paper_that_sets_the_text_off_gets_no_outline() -> None:
    page = _page((1, 1, 1), None)

    draw_lettering_halo(page, AREA, _writer((0, 0, 0)))

    assert page.get_images() == []


def test_dark_text_on_busy_artwork_gets_a_light_outline() -> None:
    page = _page((1, 1, 1), (0, 0, 0))
    before = _brightness(page)

    draw_lettering_halo(page, AREA, _writer((0, 0, 0)))

    assert len(page.get_images()) == 1
    solid = _solid_outline(page)
    assert solid.size
    # The paper tone around dark lettering is light.
    assert solid.min() > 200
    assert _brightness(page) > before


def test_light_text_on_busy_light_artwork_gets_a_dark_outline() -> None:
    page = _page((0.9, 0.9, 0.9), (0.6, 0.6, 0.6))

    draw_lettering_halo(page, AREA, _writer((1, 1, 1)))

    solid = _solid_outline(page)
    assert solid.size
    assert solid.max() < 60


def test_dark_text_on_dark_artwork_gets_a_white_outline_not_a_dark_one() -> None:
    page = _page((0.05, 0.05, 0.05), (0.2, 0.2, 0.2))

    draw_lettering_halo(page, AREA, _writer((0, 0, 0)))

    solid = _solid_outline(page)
    assert solid.size
    assert solid.min() > 240


def test_an_outline_that_cannot_be_encoded_is_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page = _page((1, 1, 1), (0, 0, 0))
    monkeypatch.setattr(lettering_halo.cv2, "imencode", lambda *args: (False, None))

    with pytest.raises(RuntimeError, match="outline"):
        draw_lettering_halo(page, AREA, _writer((0, 0, 0)))
