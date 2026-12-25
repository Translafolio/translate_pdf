from typing import cast

import pymupdf


def has_visible_text(page: pymupdf.Page) -> bool:
    """Tell whether a page prints text. Scans often hide their OCR text instead."""
    return any(is_visible_trace(trace) for trace in page.get_texttrace())


def is_visible_trace(trace: dict[str, object]) -> bool:
    # Types 0 and 1 are filled and stroked text; the others draw nothing.
    return trace["type"] in (0, 1) and cast(float, trace["opacity"]) > 0
