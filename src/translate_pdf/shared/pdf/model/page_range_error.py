from .pdf_validation_error import PdfValidationError


class PageRangeError(PdfValidationError):
    """The pages asked for are not in the PDF."""
