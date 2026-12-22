import pymupdf


def resolve_named_links(page: pymupdf.Page) -> None:
    """Point links that use a named destination straight at their page.

    Names are stored apart from the pages, so they are lost when pages move to another
    PDF or are rearranged.
    """
    document = page.parent
    for link in page.get_links():
        if link["kind"] != pymupdf.LINK_NAMED or not link.get("xref"):
            continue
        target = link.get("page", -1)
        if not 0 <= target < document.page_count:
            continue
        # The point is in PDF coordinates already; (0, 0) stands for the whole page.
        left, top = link["to"]
        position = f"{left:g} {top:g}" if top else "null null"
        document.xref_set_key(link["xref"], "A", "null")
        document.xref_set_key(
            link["xref"],
            "Dest",
            f"[{document.page_xref(target)} 0 R /XYZ {position} 0]",
        )
