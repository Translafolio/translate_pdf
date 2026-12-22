import re
from collections.abc import Sequence

import pymupdf

from .page_links import resolve_named_links
from .page_resources import drop_unused_resources, own_dictionary

_REFERENCE = re.compile(r"(\d+) \d+ R")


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
        drop_unused_resources(document)
    if kept_fields and form_kind in ("xref", "dict"):
        # Rearranging drops the form, which would leave its fields dead.
        document.xref_set_key(document.pdf_catalog(), "AcroForm", form)
        _keep_form_fields(document, kept_fields, has_removed_pages=bool(removed_xrefs))


def _keep_form_fields(
    document: pymupdf.Document, kept_fields: set[int], *, has_removed_pages: bool
) -> None:
    """Reduce the form to the fields that kept pages show."""
    form = own_dictionary(document, document.pdf_catalog(), "AcroForm")
    if form is None:
        return
    _prune_fields(document, form, "Fields", kept_fields, set())
    # The order of calculation refers to fields too, which would keep their values.
    calculated = [
        field for field in _references(document, form, "CO") if field in kept_fields
    ]
    document.xref_set_key(form, "CO", _array(calculated) if calculated else "null")
    if has_removed_pages:
        # A second description of the whole form, with the values of every page.
        document.xref_set_key(form, "XFA", "null")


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

    Groups with a kept field are added to ``kept_fields``. Return whether any field is
    left.
    """
    remaining: list[int] = []
    for field in _references(document, xref, key):
        if field in seen:
            continue
        seen.add(field)
        if document.xref_get_key(field, "Kids")[0] in ("array", "xref"):
            is_kept = _prune_fields(document, field, "Kids", kept_fields, seen)
        else:
            is_kept = field in kept_fields
        if is_kept:
            remaining.append(field)
            kept_fields.add(field)
    document.xref_set_key(xref, key, _array(remaining))
    return bool(remaining)


def _references(document: pymupdf.Document, xref: int, key: str) -> list[int]:
    """Return the objects that the array under ``key`` refers to."""
    kind, value = document.xref_get_key(xref, key)
    if kind == "xref":
        value = document.xref_object(int(value.split()[0]))
    return [int(number) for number in _REFERENCE.findall(value)]


def _array(xrefs: list[int]) -> str:
    return f"[{' '.join(f'{xref} 0 R' for xref in xrefs)}]"
