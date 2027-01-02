"""Translate explicit viewer coordinates to the step pages used for rendering."""

from collections.abc import Sequence

from translate_pdf.ocr2pdf.model.metadata import BoundingBox
from translate_pdf.text2pdf.model.manual_box import ManualBox
from translate_pdf.text2pdf.model.rendered_run import RenderedRun
from translate_pdf.text2pdf.utils.text_line_grouping import _read_font_size

from ..model.text_edit import TextEdit


def manual_boxes_by_page(
    run: RenderedRun, edits: Sequence[TextEdit]
) -> dict[int, list[ManualBox]]:
    """Leave text-only changes to the existing document and manga renderers."""
    result: dict[int, list[ManualBox]] = {}
    pages = {page.page: page.text for page in run.translation.data}
    for edit in edits:
        if not edit.show_original and all(
            value is None
            for value in (
                edit.bbox,
                edit.background_enabled,
                edit.background_color,
                edit.background_opacity,
                edit.text_opacity,
                edit.font_size,
            )
        ):
            continue
        number = run.pages.step_page(edit.page)
        if number is None or number not in pages:
            raise ValueError(f"No translation for page {edit.page}")
        original = pages[number][edit.index] if edit.index is not None else None
        if edit.bbox is not None:
            bounds = BoundingBox(*edit.bbox)
        else:
            assert original is not None
            bounds = original.bounding_box
        result.setdefault(number, []).append(
            ManualBox(
                index=edit.index,
                bounds=bounds,
                text=edit.translation,
                background=None
                if edit.background_enabled is False
                else edit.background_color or "#ffffff",
                background_opacity=1.0
                if edit.background_opacity is None
                else edit.background_opacity,
                text_opacity=1.0 if edit.text_opacity is None else edit.text_opacity,
                font_size=edit.font_size
                or (_read_font_size(original.font_size) if original else 12.0),
                show_original=bool(edit.show_original),
                font_family=(original.font_family or "") if original else "",
            )
        )
    return result
