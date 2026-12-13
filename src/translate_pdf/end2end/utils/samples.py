"""Build original synthetic inputs; persist bytes before exporting fixtures."""

import html
from collections.abc import Callable

import pymupdf

from ..model.benchmark_case import BenchmarkCase
from ..model.constant import (
    SAMPLE_FONTS,
    SAMPLE_PAPER_COLOR,
    SAMPLE_SCANNED_STYLES,
    SAMPLE_VERTICAL_PUNCTUATION,
    SAMPLE_VERTICAL_STYLES,
)
from ..model.reference_page import ReferencePage
from .sample_artwork import load_sample_artwork
from .scientific_papers import render_scientific_paper


def build_sample_pdf(case: BenchmarkCase, persist: Callable[[bytes], None]) -> bytes:
    artwork = load_sample_artwork(case.artwork_sha256) if case.artwork_sha256 else None
    with pymupdf.open() as document:
        for reference in case.pages:
            page = document.new_page(width=595, height=_sample_page_height(case, artwork))
            _render_sample_page(page, case, reference, artwork)
        content = _serialize_sample(document, case.style in SAMPLE_SCANNED_STYLES)
    persist(content)
    return content


def _sample_page_height(case: BenchmarkCase, artwork: bytes | None) -> float:
    if artwork is None:
        return 1560.0 if case.style == "manhwa" else 842.0
    image = pymupdf.Pixmap(artwork)
    return 595 * image.height / image.width


def _sample_font(case: BenchmarkCase) -> str:
    return SAMPLE_FONTS.get(case.source_language.value, "helv")


def _render_sample_page(
    page: pymupdf.Page,
    case: BenchmarkCase,
    reference: ReferencePage,
    artwork: bytes | None,
) -> None:
    source = reference.source
    if case.style in {"manga", "manhwa"}:
        _comic(
            page,
            source.splitlines(),
            case.style == "manga",
            artwork,
            font=_sample_font(case),
        )
        return
    if _render_scientific_chart(page, case, source):
        return
    if case.style in SAMPLE_VERTICAL_STYLES:
        if case.style == "scanned-vertical":
            page.draw_rect(page.rect, color=None, fill=SAMPLE_PAPER_COLOR)
        _render_vertical_sample(page, reference, _sample_font(case))
        return
    if case.style == "scientific":
        _render_scientific_text(page, source)
        return
    _render_regular_sample(page, case, source)


def _render_scientific_chart(
    page: pymupdf.Page, case: BenchmarkCase, source: str
) -> bool:
    if case.style not in {"scientific-line", "scientific-bar"}:
        return False
    render_scientific_paper(page, source, bars=case.style == "scientific-bar")
    return True


def _render_vertical_sample(
    page: pymupdf.Page, reference: ReferencePage, font: str
) -> None:
    lines = reference.source.splitlines()
    # Columns run right to left; leave room beside each one for furigana.
    step = min(100.0, 440.0 / max(1, len(lines) - 1))
    for index, line in enumerate(lines):
        _vertical(
            page,
            line,
            500 - index * step,
            90,
            22,
            26,
            max_rows=26,
            font=font,
            ruby=_ruby_spans(line, reference.ruby),
        )


def _ruby_spans(
    line: str, ruby: tuple[tuple[str, str], ...]
) -> dict[int, tuple[int, str]]:
    """Map each annotated word's first character to its length and reading."""
    spans: dict[int, tuple[int, str]] = {}
    covered: set[int] = set()
    for word, reading in sorted(ruby, key=lambda item: -len(item[0])):
        start = line.find(word)
        while start >= 0:
            indices = set(range(start, start + len(word)))
            if not indices & covered:
                spans[start] = (len(word), reading)
                covered |= indices
            start = line.find(word, start + 1)
    return spans


def _render_scientific_text(page: pymupdf.Page, source: str) -> None:
    heading, _, body = source.partition("\n")
    _textbox(page, pymupdf.Rect(48, 50, 547, 100), heading, "tibo", 20)
    page.draw_line((48, 103), (547, 103), color=(0.2, 0.3, 0.4), width=1)
    _textbox(page, pymupdf.Rect(48, 125, 547, 790), body, "tiro", 13)


def _render_regular_sample(
    page: pymupdf.Page, case: BenchmarkCase, source: str
) -> None:
    _textbox(page, pymupdf.Rect(48, 72, 547, 760), source, _sample_font(case), 16)


def _serialize_sample(document: pymupdf.Document, scanned: bool) -> bytes:
    if not scanned:
        # HTML text boxes embed whole fallback fonts; keep only the used glyphs.
        document.subset_fonts()
        return document.tobytes(garbage=4, deflate=True, no_new_id=True)
    with pymupdf.open() as scanned_document:
        for page_number in range(document.page_count):
            page = document.load_page(page_number)
            target = scanned_document.new_page(
                width=page.rect.width, height=page.rect.height
            )
            target.insert_image(target.rect, pixmap=page.get_pixmap(dpi=160))
        return scanned_document.tobytes(garbage=4, deflate=True, no_new_id=True)


def _textbox(
    page: pymupdf.Page, rect: pymupdf.Rect, text: str, font: str, size: float
) -> None:
    if font in SAMPLE_FONTS.values():
        fits = _html_textbox(page, rect, text, size, line_height=1.65)
    else:
        fits = (
            page.insert_textbox(
                rect, text, fontname=font, fontsize=size, lineheight=1.65
            )
            >= 0
        )
    if not fits:
        raise ValueError("Sample text does not fit on its page")


def _html_textbox(
    page: pymupdf.Page,
    rect: pymupdf.Rect,
    text: str,
    size: float,
    *,
    line_height: float = 1.2,
    centred: bool = False,
) -> bool:
    """Lay out CJK text with per-glyph font fallback, so digits stay narrow."""
    markup = html.escape(text).replace("\n", "<br>")
    align = "center" if centred else "left"
    spare, _ = page.insert_htmlbox(
        rect,
        markup,
        css=f"* {{font-size: {size}px; line-height: {line_height}; text-align: {align};}}",
        scale_low=1,
    )
    return spare >= 0


def _vertical(
    page: pymupdf.Page,
    text: str,
    x: float,
    y: float,
    size: float,
    spacing: float,
    max_rows: int = 12,
    *,
    font: str = "japan",
    ruby: dict[int, tuple[int, str]] | None = None,
) -> None:
    # Upright glyphs, top-to-bottom columns moving right-to-left.
    for index, character in enumerate(text):
        column, row = divmod(index, max_rows)
        offset_x, offset_y = (
            (size * 0.5, -size * 0.45)
            if character in SAMPLE_VERTICAL_PUNCTUATION
            else (0, 0)
        )
        page.insert_text(
            (x - column * spacing + offset_x, y + row * spacing + offset_y),
            character,
            fontname=font,
            fontsize=size,
        )
    for start, (length, reading) in (ruby or {}).items():
        column, row = divmod(start, max_rows)
        _ruby(page, reading, x - column * spacing + size, y, row, length, size, spacing)


def _ruby(
    page: pymupdf.Page,
    reading: str,
    x: float,
    y: float,
    row: int,
    length: int,
    size: float,
    spacing: float,
) -> None:
    """Draw a reading in small type to the right of its word, centred on it."""
    ruby_size = size * 0.45
    step = min(ruby_size * 1.1, length * spacing / len(reading))
    top = y + row * spacing - size * 0.88
    centre = top + (length * spacing - (spacing - size)) / 2
    first = centre - len(reading) * step / 2 + ruby_size * 0.88
    for index, character in enumerate(reading):
        page.insert_text(
            (x, first + index * step),
            character,
            fontname="japan",
            fontsize=ruby_size,
        )


def _comic(
    page: pymupdf.Page,
    lines: list[str],
    manga: bool,
    artwork: bytes | None,
    *,
    font: str = "helv",
) -> None:
    if len(lines) != 4:
        raise ValueError("Comic fixtures need four speech bubbles")
    if artwork is not None:
        _illustrated_comic(page, lines, manga, artwork, font=font)
        return
    for index, line in enumerate(lines):
        _comic_panel(page, line, index, manga, font)


def _comic_panel(
    page: pymupdf.Page,
    line: str,
    index: int,
    manga: bool,
    font: str,
) -> None:
    x, y, width, height, background = _comic_panel_geometry(index, manga)
    page.draw_rect(
        pymupdf.Rect(x, y, x + width, y + height),
        color=(0.1, 0.1, 0.15),
        fill=background,
        width=2,
    )
    center = x + width * 0.32
    page.draw_circle(
        (center, y + height - 102), 30, color=(0.1, 0.1, 0.15), fill=(1, 0.95, 0.87)
    )
    page.draw_line(
        (center, y + height - 72),
        (center, y + height - 16),
        color=(0.15, 0.2, 0.3),
        width=16,
    )
    page.draw_circle((center - 10, y + height - 105), 2, fill=(0, 0, 0))
    page.draw_circle((center + 10, y + height - 105), 2, fill=(0, 0, 0))
    bubble = pymupdf.Rect(x + 18, y + 15, x + width - 18, y + (245 if manga else 140))
    page.draw_oval(bubble, color=(0.1, 0.1, 0.15), fill=(1, 1, 1), width=1.5)
    if manga:
        _vertical(page, line, bubble.x1 - 65, bubble.y0 + 30, 15, 17)
    else:
        _textbox(
            page,
            pymupdf.Rect(bubble.x0 + 40, bubble.y0 + 30, bubble.x1 - 40, bubble.y1 - 15),
            line,
            font,
            15,
        )


def _comic_panel_geometry(
    index: int,
    manga: bool,
) -> tuple[float, float, float, float, tuple[float, float, float]]:
    if manga:
        return (
            310 - (index % 2) * 285,
            24 + (index // 2) * 400,
            260,
            380,
            (0.94, 0.94, 0.94),
        )
    background = (0.87, 0.93, 0.98) if index % 2 else (0.98, 0.91, 0.86)
    return 28, 24 + index * 385, 539, 345, background


def _illustrated_comic(
    page: pymupdf.Page,
    lines: list[str],
    manga: bool,
    artwork: bytes,
    *,
    font: str = "helv",
) -> None:
    page.insert_image(page.rect, stream=artwork)
    width, height = page.rect.width, page.rect.height
    for index, line in enumerate(lines):
        bubble = _illustrated_bubble(index, width, height, manga)
        page.draw_oval(bubble, color=(0.08, 0.08, 0.1), fill=(1, 1, 1), width=1.2)
        if manga:
            _illustrated_manga_text(page, bubble, line)
        else:
            _illustrated_comic_text(page, bubble, line, font)


def _illustrated_bubble(
    index: int, width: float, height: float, manga: bool
) -> pymupdf.Rect:
    if manga:
        left = (0.505 if index % 2 == 0 else 0.005) * width
        top = (0.005 + (index // 2) * 0.5) * height
        return pymupdf.Rect(
            left + width * 0.33,
            top + height * 0.02,
            left + width * 0.482,
            top + height * 0.19,
        )
    top = height * index / 4
    return pymupdf.Rect(
        width * 0.32, top + height * 0.008, width * 0.955, top + height * 0.058
    )


def _illustrated_manga_text(
    page: pymupdf.Page, bubble: pymupdf.Rect, line: str
) -> None:
    size, spacing = 14.0, 17.0
    columns = 2 if len(line) > 8 else 1
    rows = (len(line) + columns - 1) // columns
    x = bubble.x0 + bubble.width / 2 - size / 2 + (columns - 1) * spacing / 2
    y = bubble.y0 + (bubble.height - rows * spacing) / 2 + size
    _vertical(page, line, x, y, size, spacing, rows)


def _illustrated_comic_text(
    page: pymupdf.Page, bubble: pymupdf.Rect, line: str, font: str
) -> None:
    rect = pymupdf.Rect(
        bubble.x0 + 22,
        bubble.y0 + bubble.height / 2 - 10,
        bubble.x1 - 22,
        bubble.y1 - 6,
    )
    if font in SAMPLE_FONTS.values():
        fits = _html_textbox(page, rect, line, 14, centred=True)
    else:
        fits = (
            page.insert_textbox(
                rect,
                line,
                fontname=font,
                fontsize=14,
                align=pymupdf.TEXT_ALIGN_CENTER,
            )
            >= 0
        )
    if not fits:
        raise ValueError("Comic dialogue does not fit its speech bubble")
