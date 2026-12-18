"""Rebuild the printed rows of a block from its styled text runs."""

from collections import Counter
from itertools import groupby
from statistics import median

from ...shared.document.model.formula_mark import FormulaMark
from ...shared.document.utils.font_style import (
    is_bold_font,
    is_italic_font,
    is_variable_font,
)
from ...shared.document.utils.text_markup import write_formula_mark
from ..model.constant import (
    LINE_SPAN_MAXIMUM_GAP_RATIO,
    ROW_BASELINE_TOLERANCE_RATIO,
    ROW_SCRIPT_GAP_RATIO,
    ROW_WORD_GAP_RATIO,
    SCRIPT_MAXIMUM_SIZE_RATIO,
    SCRIPT_MINIMUM_SHIFT_RATIO,
)
from ..model.metadata import TextSpan
from ..model.text_fragment import TextFragment


def build_rows(
    fragments: list[TextFragment],
    *,
    scripts: bool,
    cell_gap: float = LINE_SPAN_MAXIMUM_GAP_RATIO,
) -> list[list[TextSpan]]:
    """Return the rows of a block from top to bottom, each as its separate cells.

    ``cell_gap`` is the gap between two cells, in font sizes.

    PyMuPDF splits a line at every change of style, and places formulas on lines
    of their own, so rows are found again from where the runs stand.
    """
    usual = _usual_size(fragments)
    styles = _usual_styles(fragments)
    return [
        [
            _join_cell(cell, usual, styles, scripts=scripts)
            for cell in _split_cells(row, usual * cell_gap)
        ]
        for row in _group_rows(fragments, usual)
    ]


def _usual_size(fragments: list[TextFragment]) -> float:
    sizes: Counter[float] = Counter()
    for fragment in fragments:
        sizes[fragment.size] += len(fragment.text.strip())
    return sizes.most_common(1)[0][0]


def _usual_styles(fragments: list[TextFragment]) -> frozenset[str]:
    """Return the style tags that most of a block has, which need no mark."""
    total = sum(len(item.text) for item in fragments)
    tests = {"b": is_bold_font, "i": is_italic_font}
    return frozenset(
        tag
        for tag, test in tests.items()
        if sum(len(item.text) for item in fragments if test(item.font, item.flags)) * 2
        > total
    )


def _is_full_size(fragment: TextFragment, usual: float) -> bool:
    return not fragment.formula and fragment.size > usual * SCRIPT_MAXIMUM_SIZE_RATIO


def _group_rows(
    fragments: list[TextFragment], usual: float
) -> list[list[TextFragment]]:
    visible = [fragment for fragment in fragments if fragment.text.strip()]
    # Full-size runs set the rows; small ones then join the nearest row.
    full = [item for item in visible if _is_full_size(item, usual)] or visible
    rows: list[list[TextFragment]] = []
    for fragment in sorted(full, key=lambda item: item.baseline):
        tolerance = max(usual, fragment.size) * ROW_BASELINE_TOLERANCE_RATIO
        if rows and fragment.baseline - _baseline(rows[-1]) <= tolerance:
            rows[-1].append(fragment)
        else:
            rows.append([fragment])
    baselines = [_baseline(row) for row in rows]
    anchored = {id(fragment) for fragment in full}
    for fragment in fragments:
        if id(fragment) in anchored:
            continue
        nearest = min(
            range(len(rows)),
            key=lambda index: abs(baselines[index] - fragment.baseline),
        )
        rows[nearest].append(fragment)
    return rows


def _baseline(row: list[TextFragment]) -> float:
    return median(fragment.baseline for fragment in row)


def _split_cells(
    row: list[TextFragment], gap: float
) -> list[list[TextFragment]]:
    ordered = sorted(row, key=lambda item: (item.bbox[0], item.bbox[2]))
    while not ordered[-1].text.strip():
        ordered.pop()
    while not ordered[0].text.strip():
        ordered.pop(0)
    cells = [[ordered[0]]]
    visible_right = ordered[0].bbox[2]
    for fragment in ordered[1:]:
        if not fragment.text.strip():
            cells[-1].append(fragment)
            continue
        # The dots after an entry of a table of contents belong to it.
        if fragment.bbox[0] - visible_right > gap and fragment.text.strip()[0] != ".":
            cells.append([fragment])
        else:
            cells[-1].append(fragment)
        visible_right = max(visible_right, fragment.bbox[2])
    return cells


def _join_cell(
    cell: list[TextFragment], usual: float, styles: frozenset[str], *, scripts: bool
) -> TextSpan:
    visible = [fragment for fragment in cell if fragment.text.strip()]
    full = [item for item in visible if _is_full_size(item, usual)] or visible
    dominant = max(full, key=lambda item: (len(item.text.strip()), item.size))
    baseline = median(item.baseline for item in full)
    tagged = [
        (fragment, _script_tag(fragment, dominant.size, baseline) if scripts else "")
        for fragment in cell
    ]
    text = ""
    open_tag = ""
    right: float | None = None
    for fragment, tag in _order_scripts(tagged):
        if not fragment.text.strip():
            if not open_tag:
                text += " "
            continue
        gap = 0.0 if right is None else fragment.bbox[0] - right
        limit = ROW_SCRIPT_GAP_RATIO if tag else ROW_WORD_GAP_RATIO
        apart = gap > dominant.size * limit
        if open_tag and (tag != open_tag or apart):
            text += f"</{open_tag}>"
            open_tag = ""
        if apart:
            text += " "
        elif tag:
            # PyMuPDF writes a space into the slant of a letter before its script.
            text = text.rstrip()
        if tag and not open_tag:
            text += f"<{tag}>"
            open_tag = tag
        text += _fragment_text(
            fragment, _style_tag(fragment, styles) if scripts else "", script=bool(tag)
        )
        right = max(fragment.bbox[2], right or 0.0)
    if open_tag:
        text += f"</{open_tag}>"
    return {
        "text": " ".join(text.split()),
        "font": dominant.font,
        "size": dominant.size,
        "bbox": (
            min(item.bbox[0] for item in visible),
            min(item.bbox[1] for item in visible),
            max(item.bbox[2] for item in visible),
            max(item.bbox[3] for item in visible),
        ),
    }


def _order_scripts(
    tagged: list[tuple[TextFragment, str]],
) -> list[tuple[TextFragment, str]]:
    """Write a subscript and the superscript above it one after the other."""
    ordered: list[tuple[TextFragment, str]] = []
    for is_script, group in groupby(tagged, key=lambda item: bool(item[1])):
        items = list(group)
        if is_script:
            items.sort(key=lambda item: item[1])
        ordered.extend(items)
    return ordered


def _fragment_text(fragment: TextFragment, style: str, *, script: bool) -> str:
    if fragment.formula:
        return write_formula_mark(
            FormulaMark(fragment.bbox, fragment.baseline, fragment.text.strip())
        )
    letters = fragment.text.strip()
    marked = f"<{style}>{letters}</{style}>" if style else letters
    return marked if script else fragment.text.replace(letters, marked, 1)


def _style_tag(fragment: TextFragment, usual: frozenset[str]) -> str:
    """Return the tag of a run set in another style than its block, if any."""
    if is_variable_font(fragment.font):
        return "i"
    if sum(character.isalpha() for character in fragment.text) < 2:
        return ""
    if "b" not in usual and is_bold_font(fragment.font, fragment.flags):
        return "b"
    if "i" not in usual and is_italic_font(fragment.font, fragment.flags):
        return "i"
    return ""


def _script_tag(fragment: TextFragment, size: float, baseline: float) -> str:
    if (
        fragment.formula
        or not fragment.text.strip()
        or fragment.size > size * SCRIPT_MAXIMUM_SIZE_RATIO
    ):
        return ""
    shift = fragment.baseline - baseline
    if shift < -size * SCRIPT_MINIMUM_SHIFT_RATIO:
        return "sup"
    return "sub" if shift > size * SCRIPT_MINIMUM_SHIFT_RATIO else ""

