import re
from collections.abc import Sequence

import pymupdf

from .page_links import resolve_named_links


def keep_pages(document: pymupdf.Document, pages: Sequence[int]) -> None:
    """Reduce ``document`` to the 1-based ``pages``, in that order.

    Nothing of the other pages stays in the file. A page can be used more than once.
    """
    indexes = [page - 1 for page in pages]
    kept_xrefs = {document.page_xref(index) for index in indexes}
    removed_xrefs = {
        document.page_xref(index) for index in range(document.page_count)
    } - kept_xrefs
    # Form fields that the kept pages show.
    kept_fields: set[int] = set()
    for index in set(indexes):
        page = document[index]
        resolve_named_links(page)
        kept_fields.update(widget.xref for widget in page.widgets())
    form_kind, form = document.xref_get_key(document.pdf_catalog(), "AcroForm")

    document.select(_with_copies(document, indexes))

    if removed_xrefs:
        # The tagged structure can repeat the text of removed pages, and it and other
        # objects can still refer to them, which would keep them in the file.
        document.xref_set_key(document.pdf_catalog(), "StructTreeRoot", "null")
        for xref in removed_xrefs:
            document.update_object(xref, "null")
    if kept_fields and form_kind in ("xref", "dict"):
        # Rearranging drops the form, which would leave its fields dead.
        document.xref_set_key(document.pdf_catalog(), "AcroForm", form)
        _prune_fields(
            document, document.pdf_catalog(), "AcroForm/Fields", kept_fields, set()
        )


def _with_copies(document: pymupdf.Document, indexes: list[int]) -> list[int]:
    """Copy pages that are used again, as a page object may only be used once."""
    used: set[int] = set()
    order: list[int] = []
    for index in indexes:
        if index in used:
            document.fullcopy_page(index)
            order.append(document.page_count - 1)
        else:
            used.add(index)
            order.append(index)
    return order


def _prune_fields(
    document: pymupdf.Document,
    xref: int,
    key: str,
    kept_fields: set[int],
    seen: set[int],
) -> bool:
    """Drop the form fields under ``key`` that no kept page shows.

    Return whether any field is left.
    """
    kind, value = document.xref_get_key(xref, key)
    if kind == "xref":
        value = document.xref_object(int(value.split()[0]))
    remaining: list[int] = []
    for match in re.findall(r"(\d+) \d+ R", value):
        field = int(match)
        if field in seen:
            continue
        seen.add(field)
        if document.xref_get_key(field, "Kids")[0] in ("array", "xref"):
            is_kept = _prune_fields(document, field, "Kids", kept_fields, seen)
        else:
            is_kept = field in kept_fields
        if is_kept:
            remaining.append(field)
    references = " ".join(f"{field} 0 R" for field in remaining)
    document.xref_set_key(xref, key, f"[{references}]")
    return bool(remaining)
