"""Set the text of document blocks, leaving space for their inline formulas."""

import re
from html import escape
from io import BytesIO

import pymupdf
from PIL import Image

from ...shared.document.model.formula_mark import FormulaMark
from ...shared.document.utils.text_markup import (
    FORMULA_MARK,
    STYLE_TAG,
    formula_marks,
    read_formula_mark,
)
from ..model.constant import (
    DOCUMENT_CAPITAL_RATIO,
    DOCUMENT_FONT_FAMILIES,
    DOCUMENT_FORMULA_LINE_HEIGHTS,
    DOCUMENT_FORMULA_MAXIMUM_LIFT,
    DOCUMENT_FORMULA_MINIMUM_SCALE,
    DOCUMENT_MINIMUM_LINE_HEIGHT,
    DOCUMENT_MINIMUM_SCALE,
    DOCUMENT_SCRIPT_SIZE_RATIO,
)
from ..model.document_block import DocumentBlock
from ..model.document_fit import DocumentFit
from ..model.font_asset import FontAsset
from .lettering_story import lettering_font_faces

type Box = tuple[float, float, float, float]

_BLANK_IMAGE = "blank.png"
# A variable, its scripts and what touches them, such as "(d<sub>k</sub>)".
_SYMBOL = re.compile(r"[^\s<>]*(?:<(sub|sup|i)>[^\s]*?</\1>[^\s<>]*)+")


def document_archive(fonts: tuple[FontAsset, ...]) -> pymupdf.Archive:
    """Return the files a story needs; ``fonts`` holds only a configured family."""
    blank = BytesIO()
    Image.new("RGBA", (1, 1), (0, 0, 0, 0)).save(blank, "PNG")
    archive = pymupdf.Archive()
    archive.add(blank.getvalue(), _BLANK_IMAGE)
    for index, asset in enumerate(fonts):
        archive.add(
            asset.path.resolve().as_posix(), path=f"font-{index}/{asset.path.name}"
        )
    return archive


def fit_block(
    block: DocumentBlock,
    room: Box,
    archive: pymupdf.Archive,
    fonts: tuple[FontAsset, ...],
) -> DocumentFit | None:
    """Return the largest setting of a block, tightening its rows before shrinking.

    Rows with tall formulas are tightened last, as those would touch their neighbors.
    """
    best: DocumentFit | None = None
    for line_height in line_heights(block):
        if best is not None and line_height < block.line_height and _has_tall_formula(block):
            break
        scale = _largest_scale(block, room, line_height, archive, fonts)
        if scale is not None and (best is None or scale > best.scale + 0.01):
            best = DocumentFit(room, scale, line_height)
        if best is not None and best.scale >= 1:
            break
    return best


def line_heights(block: DocumentBlock) -> list[float]:
    """Return the row pitches to try for a block, the widest one first."""
    usual = [block.line_height, min(block.line_height, DOCUMENT_MINIMUM_LINE_HEIGHT)]
    if not _has_tall_formula(block):
        return list(dict.fromkeys(usual))
    wider = [item for item in DOCUMENT_FORMULA_LINE_HEIGHTS if item > block.line_height]
    return list(dict.fromkeys([*wider, *usual]))


def _has_tall_formula(block: DocumentBlock) -> bool:
    pitch = block.line_height * block.size
    return any(
        mark.bbox[3] - mark.bbox[1] > pitch for mark in formula_marks(block.text)
    )


def fits_at(
    block: DocumentBlock,
    fit: DocumentFit,
    archive: pymupdf.Archive,
    fonts: tuple[FontAsset, ...],
) -> bool:
    more, _ = _story(block, fit.scale, fit.line_height, archive, fonts).place(
        _story_rect(block, fit)
    )
    return not more


def _largest_scale(
    block: DocumentBlock,
    room: Box,
    line_height: float,
    archive: pymupdf.Archive,
    fonts: tuple[FontAsset, ...],
) -> float | None:
    low, high = DOCUMENT_MINIMUM_SCALE, 1.0
    if fits_at(block, DocumentFit(room, high, line_height), archive, fonts):
        return high
    if not fits_at(block, DocumentFit(room, low, line_height), archive, fonts):
        return None
    while high - low > 0.01:
        middle = (low + high) / 2
        if fits_at(block, DocumentFit(room, middle, line_height), archive, fonts):
            low = middle
        else:
            high = middle
    return low


def _story_rect(block: DocumentBlock, fit: DocumentFit) -> pymupdf.Rect:
    """Return the area to set a block in, from the top of its first line box."""
    x0, y0, x1, y1 = fit.room
    # A line box is taller than the letters that the room was measured on.
    spare = max(0.0, fit.line_height - 0.94) * block.size * fit.scale
    # A lone row keeps its size; its letters may be a little wider than the source.
    return pymupdf.Rect(0, 0, x1 - x0 + 0.5, y1 - y0 + spare + 0.5)


def _story(
    block: DocumentBlock,
    scale: float,
    line_height: float,
    archive: pymupdf.Archive,
    fonts: tuple[FontAsset, ...],
) -> pymupdf.Story:
    family = DOCUMENT_FONT_FAMILIES[block.family]
    if fonts:
        family = ", ".join(f"Lettering{index}" for index in range(len(fonts)))
    size = block.size * scale
    css = (
        lettering_font_faces(fonts)
        + f"* {{font-family: {family}; line-height: {line_height:g};}}"
        f"body {{margin: 0; font-size: {size:g}pt; color: {block.color};}}"
        f"p {{margin: 0; text-align: {block.alignment};"
        f"font-weight: {'bold' if block.bold else 'normal'};"
        f"font-style: {'italic' if block.italic else 'normal'};"
        f"margin-left: {block.hanging * scale:g}pt;"
        f"text-indent: {(block.indent - block.hanging) * scale:g}pt;}}"
        f"sub, sup {{font-size: {size * DOCUMENT_SCRIPT_SIZE_RATIO:g}pt;}}"
    )
    return pymupdf.Story(
        f"<p>{_block_html(block, scale, line_height)}</p>",
        user_css=css,
        archive=archive,
    )


def _block_html(block: DocumentBlock, scale: float, line_height: float) -> str:
    """Return HTML with blank images as wide as the formulas of the text."""
    html = ""
    position = 0
    for match in FORMULA_MARK.finditer(block.text):
        html += _styled_html(block.text[position : match.start()])
        width, ascent, _ = _formula_extent(
            read_formula_mark(match), block, scale, line_height
        )
        html += (
            f'<img src="{_BLANK_IMAGE}" '
            f'style="width:{width:g}pt;height:{ascent:g}pt"/>'
        )
        position = match.end()
    return html + _styled_html(block.text[position:])


def _formula_extent(
    mark: FormulaMark, block: DocumentBlock, scale: float, line_height: float
) -> tuple[float, float, float]:
    """Return the width of a formula and its reach over and under the baseline."""
    x0, y0, x1, y1 = mark.bbox
    size = block.size * scale
    descent = max(0.0, y1 - mark.baseline) * scale
    free = (line_height - DOCUMENT_CAPITAL_RATIO) * size - 0.4
    shrink = 1.0
    if descent > free:
        shrink = max(DOCUMENT_FORMULA_MINIMUM_SCALE, free / descent)
    descent *= shrink
    lift = min(max(0.0, descent - free), size * DOCUMENT_FORMULA_MAXIMUM_LIFT)
    ascent = max(1.0, (mark.baseline - y0) * scale * shrink + lift)
    return (x1 - x0) * scale * shrink, ascent, descent - lift


def _styled_html(text: str) -> str:
    """Escape text, keeping its style tags and the symbols they form on one row."""
    html = ""
    position = 0
    for match in _SYMBOL.finditer(text):
        html += _tagged_html(text[position : match.start()])
        html += (
            f'<span style="white-space:nowrap">{_tagged_html(match.group())}</span>'
        )
        position = match.end()
    return html + _tagged_html(text[position:])


def _tagged_html(text: str) -> str:
    """Escape text, keeping its style tags and dropping any that has no pair."""
    html = ""
    opened: list[str] = []
    position = 0
    for match in STYLE_TAG.finditer(text):
        html += escape(text[position : match.start()])
        position = match.end()
        closing, tag = match.groups()
        if not closing and tag not in opened:
            opened.append(tag)
            html += f"<{tag}>"
        elif closing and opened and opened[-1] == tag:
            opened.pop()
            html += f"</{tag}>"
    html += escape(text[position:])
    return html + "".join(f"</{tag}>" for tag in reversed(opened))


def draw_blocks(
    page: pymupdf.Page,
    fitted: list[tuple[DocumentBlock, DocumentFit]],
    formulas: pymupdf.Document | None,
    archive: pymupdf.Archive,
    fonts: tuple[FontAsset, ...],
) -> None:
    """Write the blocks on a page, then each formula into the space left for it.

    ``formulas`` has one page per formula, in the order of the blocks' text.
    """
    output = BytesIO()
    writer = pymupdf.DocumentWriter(output)
    for block, fit in fitted:
        area = _story_rect(block, fit)
        device = writer.begin_page(area)
        story = _story(block, fit.scale, fit.line_height, archive, fonts)
        story.place(area)
        story.draw(device)
        writer.end_page()
    writer.close()
    with pymupdf.open("pdf", output.getvalue()) as draft:
        draft.subset_fonts()
        first_formula = 0
        for number, (block, fit) in enumerate(fitted):
            drafted = draft[number]
            x, y = _origin(block, fit, drafted)
            page.show_pdf_page(drafted.rect + (x, y, x, y), draft, number)
            if formulas is not None:
                first_formula = _place_formulas(
                    page, block, fit, drafted, (x, y), formulas, first_formula
                )


def _origin(
    block: DocumentBlock, fit: DocumentFit, drafted: pymupdf.Page
) -> tuple[float, float]:
    """Return where to put a drafted block, so that its first rows line up."""
    size = block.size * fit.scale
    baselines = [
        span["origin"][1]
        for text in drafted.get_text("dict")["blocks"]
        for line in text.get("lines", [])
        for span in line["spans"]
        if span["size"] > size * 0.82 and span["text"].strip()
    ]
    if not baselines:
        return fit.room[0], fit.room[1]
    # Smaller text keeps the height of its capitals level with the source.
    target = block.baseline - (block.size - size) * DOCUMENT_CAPITAL_RATIO
    return fit.room[0], target - min(baselines)


def _place_formulas(
    page: pymupdf.Page,
    block: DocumentBlock,
    fit: DocumentFit,
    drafted: pymupdf.Page,
    origin: tuple[float, float],
    formulas: pymupdf.Document,
    number: int,
) -> int:
    """Place the formulas of a block and return the number of the next one."""
    spaces = [pymupdf.Rect(image["bbox"]) for image in drafted.get_image_info()]
    for mark, space in zip(formula_marks(block.text), spaces, strict=True):
        left, baseline = space.x0 + origin[0], space.y1 + origin[1]
        width, ascent, descent = _formula_extent(
            mark, block, fit.scale, fit.line_height
        )
        page.show_pdf_page(
            pymupdf.Rect(left, baseline - ascent, left + width, baseline + descent),
            formulas,
            number,
        )
        number += 1
    return number


def styled_lines(text: str) -> str:
    """Keep explicit line breaks and supported inline styles in a manual box."""
    return "<br>".join(_styled_html(text).splitlines())
