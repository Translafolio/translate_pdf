"""Copy places of a page, such as inline formulas, as they are printed."""

from collections.abc import Sequence
from io import BytesIO

import pymupdf
from pymupdf import mupdf

type Box = tuple[float, float, float, float]


def copy_places(
    drawn: pymupdf.DisplayList, places: Sequence[Box]
) -> pymupdf.Document | None:
    """Return a document with one page per place, cut to its size.

    ``drawn`` is the page as it was before erasing. Only what is drawn in a place is
    copied, so the text around it does not end up hidden in the translated page.
    """
    if not places:
        return None
    output = BytesIO()
    writer = pymupdf.DocumentWriter(output)
    for x0, y0, x1, y1 in places:
        device = writer.begin_page(pymupdf.Rect(0, 0, x1 - x0, y1 - y0))
        # DisplayList.run does not accept the device of a DocumentWriter.
        mupdf.fz_run_display_list(
            drawn.this,
            device.this,
            mupdf.FzMatrix(1, 0, 0, 1, -x0, -y0),
            mupdf.FzRect(0, 0, x1 - x0, y1 - y0),
            mupdf.FzCookie(),
        )
        writer.end_page()
    writer.close()
    return pymupdf.open("pdf", output.getvalue())


def restore_places(
    page: pymupdf.Page, drawn: pymupdf.DisplayList, places: Sequence[Box]
) -> None:
    """Draw places of a page again as they were before erasing."""
    margin = 0.3
    areas = [
        (x0 - margin, y0 - margin, x1 + margin, y1 + margin) for x0, y0, x1, y1 in places
    ]
    copies = copy_places(drawn, areas)
    if copies is None:
        return
    with copies:
        for number, area in enumerate(areas):
            page.show_pdf_page(pymupdf.Rect(area), copies, number)
