from types import SimpleNamespace

import pymupdf
import pytest

from translate_pdf.text2pdf.utils.visible_text import has_visible_text


@pytest.mark.parametrize(("render_mode", "visible"), [(0, True), (1, True), (3, False)])
def test_only_drawn_text_is_visible(render_mode: int, visible: bool) -> None:
    with pymupdf.open() as document:
        page = document.new_page(width=100, height=100)
        assert not has_visible_text(page)
        page.insert_text((10, 50), "text", render_mode=render_mode)
        assert page.get_text().strip() == "text"
        assert has_visible_text(page) is visible


def test_transparent_text_is_not_visible() -> None:
    page = SimpleNamespace(get_texttrace=lambda: [{"type": 0, "opacity": 0.0}])
    assert not has_visible_text(page)
