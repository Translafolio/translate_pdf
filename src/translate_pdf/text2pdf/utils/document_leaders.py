"""Refill the dots between an entry of a table of contents and its page number."""

import re
from dataclasses import replace

import pymupdf

from ...shared.document.model.constant import DOT_LEADER_PATTERN
from ..model.document_block import DocumentBlock
from ..model.document_fit import DocumentFit
from ..model.font_asset import FontAsset
from .document_story import fits_at

_LEADER = re.compile(DOT_LEADER_PATTERN)


def refill_leader(
    block: DocumentBlock, archive: pymupdf.Archive, fonts: tuple[FontAsset, ...]
) -> DocumentBlock:
    """Return a block with as many dots as its printed row has room for."""
    match = _LEADER.search(block.text)
    if match is None or block.rows > 1:
        return block
    x0, y0, x1, _ = block.bbox
    row = DocumentFit((x0, y0, x1, y0 + block.size), 1.0, block.line_height)
    dot = match.group().strip()[0]
    entry, number = block.text[: match.start()], block.text[match.end() :].strip()
    filled = replace(block, text=f"{entry} {number}")
    low, high = 1, round((x1 - x0) / block.size * 4)
    while high - low > 1:
        count = (low + high) // 2
        candidate = replace(block, text=f"{entry} {f'{dot} ' * count}{number}")
        if fits_at(candidate, row, archive, fonts):
            low, filled = count, candidate
        else:
            high = count
    return filled
