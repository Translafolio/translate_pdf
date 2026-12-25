from collections.abc import Callable

import pymupdf


class SubsetStory(pymupdf.Story):
    """A story whose PDF embeds only the glyphs it uses.

    ``Page.insert_htmlbox`` copies the fonts of every box into the page's document.
    Whole fonts would stay in memory, once per box, until the document is saved.
    """

    def write_with_links(
        self,
        rectfn: Callable[..., object],
        positionfn: Callable[..., object] | None = None,
        pagefn: Callable[..., object] | None = None,
    ) -> pymupdf.Document:
        draft: pymupdf.Document = super().write_with_links(
            rectfn, positionfn, pagefn
        )
        draft.subset_fonts()
        return draft
