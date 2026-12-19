"""Find the fractions, roots and large symbols printed inside sentences."""

import re

import pymupdf

from ...shared.document.utils.font_style import is_variable_font
from ..model.constant import (
    FORMULA_ACCENT_MAXIMUM_RISE_RATIO,
    FORMULA_EXTENSION_FONT_PATTERN,
    FORMULA_OVER_MAXIMUM_RATIO,
    FORMULA_OVER_MINIMUM_RATIO,
    FORMULA_RULE_MAXIMUM_LENGTH_RATIO,
    FORMULA_RULE_MAXIMUM_THICKNESS,
    FORMULA_RULE_MINIMUM_LENGTH,
    FORMULA_RULE_OVERHANG,
    FORMULA_UNDER_MAXIMUM_RATIO,
    FORMULA_UNDER_MINIMUM_RATIO,
    FRAGMENT_ASCENT_RATIO,
    FRAGMENT_DESCENT_RATIO,
    SCRIPT_MAXIMUM_SIZE_RATIO,
)
from ..model.inline_formula import InlineFormula
from ..model.text_glyph import TextGlyph

type Box = tuple[float, float, float, float]

_EXTENSION_FONT = re.compile(FORMULA_EXTENSION_FONT_PATTERN, re.IGNORECASE)
_ROOT = "√"
# Letters that TeX's extension font uses for wide hats and tildes, and for roots.
_ACCENTS = frozenset("bcdefg")
_LARGE_ROOTS = frozenset("pqrst")
# Accents that a font prints as signs of their own, over a variable.
_SMALL_ACCENTS = frozenset("\u00af\u02c9\u02c6\u02dc\u02d9\u00a8\u02c7\u02d8\u20d7^~")


def find_inline_formulas(
    page: pymupdf.Page, glyphs: list[TextGlyph]
) -> list[InlineFormula]:
    """Return the formulas of a page that need their printed form to be kept."""
    visible = [
        index
        for index, glyph in enumerate(glyphs)
        if glyph.horizontal and glyph.text.strip()
    ]
    parts: list[tuple[set[int], Box | None]] = []
    for rule in _horizontal_rules(page):
        members = _rule_members(rule, glyphs, visible)
        if members:
            parts.append((members, rule))
    for index in visible:
        if _EXTENSION_FONT.search(glyphs[index].font):
            parts.append((_symbol_members(index, glyphs, visible), None))
        elif glyphs[index].text in _SMALL_ACCENTS:
            members = _accented_glyphs(index, glyphs, visible)
            if any(is_variable_font(glyphs[member].font) for member in members):
                parts.append(({index} | members, None))
    return [
        _build_formula(members, rules, glyphs, visible)
        for members, rules in _merge_parts(parts)
    ]


def _horizontal_rules(page: pymupdf.Page) -> list[Box]:
    rules: list[Box] = []
    for drawing in page.get_drawings():
        thickness = float(drawing.get("width") or 0.0)
        for item in drawing["items"]:
            if item[0] == "l":
                start, end = item[1], item[2]
                box = pymupdf.Rect(start, end).normalize()
                box.y0 -= thickness / 2
                box.y1 += thickness / 2
            elif item[0] == "re":
                box = pymupdf.Rect(item[1])
            else:
                continue
            if (
                box.height <= FORMULA_RULE_MAXIMUM_THICKNESS
                and box.width >= FORMULA_RULE_MINIMUM_LENGTH
            ):
                rules.append((box.x0, box.y0, box.x1, box.y1))
    return rules


def _rule_members(
    rule: Box, glyphs: list[TextGlyph], visible: list[int]
) -> set[int]:
    """Return the glyphs a rule joins into a fraction or a root, or none."""
    x0, y0, x1, y1 = rule
    y = (y0 + y1) / 2
    near = [
        index
        for index in visible
        if glyphs[index].bbox[2] > x0 - 12
        and glyphs[index].bbox[0] < x1 + 12
        and abs(glyphs[index].baseline - y) <= 16
    ]
    if not near:
        return set()
    size = max(glyphs[index].size for index in near)
    if x1 - x0 > size * FORMULA_RULE_MAXIMUM_LENGTH_RATIO:
        return set()
    inside = [
        index
        for index in near
        if x0 - 0.5 <= (glyphs[index].bbox[0] + glyphs[index].bbox[2]) / 2 <= x1 + 0.5
    ]
    under = {
        index
        for index in inside
        if size * FORMULA_UNDER_MINIMUM_RATIO
        <= glyphs[index].baseline - y
        <= size * FORMULA_UNDER_MAXIMUM_RATIO
    }
    hanging = {index for index in near if _hangs_from(glyphs[index], y)}
    roots = {index for index in hanging if abs(glyphs[index].bbox[2] - x0) <= 1.5}
    if roots:
        return roots | under
    under |= hanging.intersection(inside)
    over = {
        index
        for index in inside
        if 0 <= y - glyphs[index].baseline <= size * FORMULA_OVER_MAXIMUM_RATIO
    }
    if not over or not under or any(
        glyphs[index].size > size * SCRIPT_MAXIMUM_SIZE_RATIO
        and y - glyphs[index].baseline < glyphs[index].size * FORMULA_OVER_MINIMUM_RATIO
        for index in over
    ):
        return set()
    if _continues(over, rule, glyphs, near) or _continues(under, rule, glyphs, near):
        return set()
    widest = max(_extent(over, glyphs), _extent(under, glyphs))
    return over | under if widest >= x1 - x0 - FORMULA_RULE_OVERHANG else set()


def _hangs_from(glyph: TextGlyph, y: float) -> bool:
    """Return whether a root sign starts at the height of a rule."""
    if glyph.text != _ROOT and not (
        glyph.text in _LARGE_ROOTS and _EXTENSION_FONT.search(glyph.font)
    ):
        return False
    # A root hangs from its origin, unless its font reports the true extent.
    return min(abs(glyph.baseline - y), abs(glyph.bbox[1] - y)) <= glyph.size / 4


def _continues(
    side: set[int], rule: Box, glyphs: list[TextGlyph], near: list[int]
) -> bool:
    """Return whether text goes on past the rule, as around an underlined word."""
    baselines = {round(glyphs[index].baseline) for index in side}
    for index in near:
        glyph = glyphs[index]
        if index in side or round(glyph.baseline) not in baselines:
            continue
        gap = max(glyph.bbox[0] - rule[2], rule[0] - glyph.bbox[2])
        if gap <= glyph.size / 3:
            return True
    return False


def _extent(side: set[int], glyphs: list[TextGlyph]) -> float:
    return max(glyphs[index].bbox[2] for index in side) - min(
        glyphs[index].bbox[0] for index in side
    )


def _symbol_members(
    index: int, glyphs: list[TextGlyph], visible: list[int]
) -> set[int]:
    """Return a large symbol, together with the letter when it is an accent."""
    symbol = glyphs[index]
    if symbol.text not in _ACCENTS:
        return {index}
    return {index} | _accented_glyphs(index, glyphs, visible)


def _accented_glyphs(
    index: int, glyphs: list[TextGlyph], visible: list[int]
) -> set[int]:
    """Return the letters under an accent, which is raised over tall ones."""
    symbol = glyphs[index]
    return {
        other
        for other in visible
        if other != index
        and -symbol.size / 4
        <= glyphs[other].baseline - symbol.baseline
        <= symbol.size * FORMULA_ACCENT_MAXIMUM_RISE_RATIO
        and symbol.bbox[0] - 0.5
        <= (glyphs[other].bbox[0] + glyphs[other].bbox[2]) / 2
        <= symbol.bbox[2] + 0.5
    }


def _merge_parts(
    parts: list[tuple[set[int], Box | None]],
) -> list[tuple[set[int], list[Box]]]:
    """Join parts that share a glyph, such as a fraction over a root."""
    merged: list[tuple[set[int], list[Box]]] = []
    for members, rule in parts:
        glyphs = set(members)
        rules = [] if rule is None else [rule]
        separate: list[tuple[set[int], list[Box]]] = []
        for other, other_rules in merged:
            if glyphs & other:
                glyphs |= other
                rules += other_rules
            else:
                separate.append((other, other_rules))
        merged = [*separate, (glyphs, rules)]
    return merged


def _build_formula(
    members: set[int], rules: list[Box], glyphs: list[TextGlyph], visible: list[int]
) -> InlineFormula:
    boxes = [ink_box(glyphs[index]) for index in members] + rules
    bbox = (
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    )
    return InlineFormula(
        frozenset(members), bbox, _sentence_baseline(bbox, members, glyphs, visible)
    )


def ink_box(glyph: TextGlyph) -> Box:
    """Return the area that the ink of a character takes."""
    x0, y0, x1, y1 = glyph.bbox
    top = glyph.baseline - glyph.size * FRAGMENT_ASCENT_RATIO
    bottom = glyph.baseline + glyph.size * FRAGMENT_DESCENT_RATIO
    hangs = glyph.text == _ROOT or (
        _EXTENSION_FONT.search(glyph.font) is not None and glyph.text not in _ACCENTS
    )
    if hangs:
        # Only some fonts report the true extent of a symbol below its origin.
        if y0 >= glyph.baseline - glyph.size / 5:
            return x0, y0, x1, y1
        return x0, glyph.baseline - 0.5, x1, glyph.baseline + glyph.size
    return x0, max(y0, top), x1, max(min(y1, bottom), max(y0, top))


def _sentence_baseline(
    bbox: Box, members: set[int], glyphs: list[TextGlyph], visible: list[int]
) -> float:
    """Return the baseline of the nearest full-size text beside a formula."""
    beside = [
        glyphs[index]
        for index in visible
        if index not in members
        and bbox[1] <= glyphs[index].baseline <= bbox[3] + glyphs[index].size / 4
        and not _EXTENSION_FONT.search(glyphs[index].font)
        and glyphs[index].text != _ROOT
    ]
    if not beside:
        return bbox[3]
    largest = max(glyph.size for glyph in beside)
    nearest = min(
        (
            glyph
            for glyph in beside
            if glyph.size > largest * SCRIPT_MAXIMUM_SIZE_RATIO
        ),
        key=lambda glyph: max(glyph.bbox[0] - bbox[2], bbox[0] - glyph.bbox[2]),
    )
    return nearest.baseline
