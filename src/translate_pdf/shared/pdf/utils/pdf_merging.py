import pymupdf

from .page_links import resolve_named_links

OutlineEntry = list[object]


def append_pdf(merged: pymupdf.Document, source: pymupdf.Document) -> list[OutlineEntry]:
    """Add all pages of ``source`` and return its outline with their new page numbers."""
    page_offset = merged.page_count
    first_new_xref = merged.xref_length()
    for index in range(source.page_count):
        resolve_named_links(source[index])
    outline = _moved_outline(source, page_offset)
    merged.insert_pdf(source)
    _keep_layers(merged, source, first_new_xref)
    return outline


def _moved_outline(source: pymupdf.Document, page_offset: int) -> list[OutlineEntry]:
    outline: list[OutlineEntry] = []
    for level, title, page_number, target in source.get_toc(simple=False):
        if page_number < 1:
            if target["kind"] in (pymupdf.LINK_GOTO, pymupdf.LINK_NAMED):
                # The outline names a page that doesn't exist.
                target = {"kind": pymupdf.LINK_NONE}
            outline.append([level, title, -1, target])
            continue
        if target["kind"] == pymupdf.LINK_NAMED:
            # Unlike other targets, names give the point in PDF coordinates.
            left, top = target["to"]
            height = source.page_cropbox(page_number - 1).y1
            target = {
                **target,
                "kind": pymupdf.LINK_GOTO,
                "to": pymupdf.Point(left, height - top if top else 0),
            }
        outline.append([level, title, page_number + page_offset, target])
    return outline


def _keep_layers(
    merged: pymupdf.Document, source: pymupdf.Document, first_new_xref: int
) -> None:
    """List the copied layers in the catalog, or the hidden ones would become visible."""
    layers = source.get_ocgs()
    if not layers:
        return
    hidden_names = {
        source.xref_get_key(xref, "Name")
        for xref, layer in layers.items()
        if not layer["on"]
    }
    copied = [
        xref
        for xref in range(first_new_xref, merged.xref_length())
        if merged.xref_get_key(xref, "Type") == ("name", "/OCG")
    ]
    hidden = [
        xref for xref in copied if merged.xref_get_key(xref, "Name") in hidden_names
    ]
    all_layers = _references(merged, "OCProperties/OCGs", copied)
    hidden_layers = _references(merged, "OCProperties/D/OFF", hidden)
    merged.xref_set_key(
        merged.pdf_catalog(),
        "OCProperties",
        f"<</OCGs[{all_layers}]/D<</Order[{all_layers}]/OFF[{hidden_layers}]>>>>",
    )


def _references(document: pymupdf.Document, key: str, added: list[int]) -> str:
    """Write the references of an array in the catalog, followed by ``added``."""
    kind, value = document.xref_get_key(document.pdf_catalog(), key)
    existing = value.strip("[]") if kind == "array" else ""
    return " ".join([existing, *(f"{xref} 0 R" for xref in added)])
