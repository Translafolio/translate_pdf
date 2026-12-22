"""Leave out the pictures, fonts and other objects that a page lists but never uses."""

import re

import pymupdf

from ..model.constant import PDF_DROPPED_RESOURCES

_NAME = re.compile(rb"/([^\x00\t\n\f\r ()<>\[\]{}/%]+)")
_ESCAPED_BYTE = re.compile(rb"#([0-9A-Fa-f]{2})")
_UNUSUAL_CHARACTER = re.compile(r"[^A-Za-z0-9_.+*-]")


def drop_unused_resources(document: pymupdf.Document) -> None:
    """Drop what the pages list without using it.

    Pages often share one list, which would keep the pictures of removed pages in the
    file. The drawing instructions stay as they are, since rewriting them can change
    how a page looks.
    """
    seen: set[int] = set()
    for index in range(document.page_count):
        page = document[index]
        _drop_unused(document, page.xref, _names(page.read_contents()), seen)


def own_dictionary(document: pymupdf.Document, xref: int, key: str) -> int | None:
    """Give an object its own copy of the dictionary under ``key``.

    Other objects that refer to the same dictionary keep the original. Return the
    copy's number, or None when there is no dictionary.
    """
    kind, value = document.xref_get_key(xref, key)
    if kind == "xref":
        value = document.xref_object(int(value.split()[0]), compressed=True)
    if not value.startswith("<<"):
        return None
    copy: int = document.get_new_xref()
    document.update_object(copy, value)
    document.xref_set_key(xref, key, f"{copy} 0 R")
    return copy


def _drop_unused(
    document: pymupdf.Document, xref: int, used: set[str], seen: set[int]
) -> None:
    resources = own_dictionary(document, xref, "Resources")
    if resources is None:
        return
    forms = _used_forms(document, resources, used, seen)
    for category in PDF_DROPPED_RESOURCES:
        entries = own_dictionary(document, resources, category)
        if entries is None:
            continue
        # Other encodings make names that aren't ASCII unreliable to compare.
        kept = {
            name: document.xref_get_key(entries, name)[1]
            for name in document.xref_get_keys(entries)
            if name in used or not name.isascii()
        }
        if "null" in kept.values():
            # A name that can't be looked up may be in use, so the list stays.
            continue
        content = "".join(f"/{_escaped(name)} {value}" for name, value in kept.items())
        document.update_object(entries, f"<<{content}>>")
    for form, names in forms.items():
        _drop_unused(document, form, names, seen)


def _used_forms(
    document: pymupdf.Document, resources: int, used: set[str], seen: set[int]
) -> dict[int, set[str]]:
    """Return the nested drawings in use, with the names that each one uses.

    Those without resources of their own use the page's, so their names join ``used``.
    """
    entries = own_dictionary(document, resources, "XObject")
    if entries is None:
        return {}
    forms: dict[int, set[str]] = {}
    waiting = list(used)
    while waiting:
        kind, value = document.xref_get_key(entries, waiting.pop())
        if kind != "xref":
            continue
        form = int(value.split()[0])
        if form in forms or document.xref_get_key(form, "Subtype")[1] != "/Form":
            continue
        names = _names(document.xref_stream(form) or b"")
        forms[form] = names
        if document.xref_get_key(form, "Resources")[0] == "null":
            waiting.extend(names - used)
            used |= names
    unseen = {form: names for form, names in forms.items() if form not in seen}
    seen.update(unseen)
    return unseen


def _names(content: bytes) -> set[str]:
    """Return every name in drawing instructions, whatever it is used for."""
    return {
        _ESCAPED_BYTE.sub(lambda match: bytes.fromhex(match[1].decode()), name).decode(
            "utf-8", "replace"
        )
        for name in _NAME.findall(content)
    }


def _escaped(name: str) -> str:
    return _UNUSUAL_CHARACTER.sub(
        lambda match: "".join(f"#{byte:02X}" for byte in match[0].encode()), name
    )
