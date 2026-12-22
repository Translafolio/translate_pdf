from dataclasses import dataclass


@dataclass(frozen=True)
class RunPageSelection:
    """How the pages a run's steps read map to the pages of the source PDF.

    The steps count the pages of the PDF they read from 1. When the run translated
    only some pages, that PDF held only those, and ``selected_pages`` lists their
    numbers in the source PDF, in order.
    """

    selected_pages: tuple[int, ...] | None

    def source_page(self, page: int) -> int:
        """Return the source PDF's number of a page that the steps read."""
        if self.selected_pages is None:
            return page
        return self.selected_pages[page - 1]

    def step_page(self, source_page: int) -> int | None:
        """Return the steps' number of a source page, or None when it was not read."""
        if self.selected_pages is None:
            return source_page
        if source_page not in self.selected_pages:
            return None
        return self.selected_pages.index(source_page) + 1
