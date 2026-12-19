from collections.abc import Callable, Sequence
from importlib import import_module
from types import SimpleNamespace

import pymupdf
import pytest

from translate_pdf.ocr2pdf.model.ocr_config import OCRConfig
from translate_pdf.ocr2pdf.model.ocr_result import OcrResult
from translate_pdf.ocr2pdf.providers.pymupdf4llm.py_mu_pdf4llm_provider import (
    PyMuPDF4LLMProvider,
)
from translate_pdf.ocr2pdf.providers.rapidocr import (
    rapidocr_provider as rapid_module,
)
from translate_pdf.ocr2pdf.providers.rapidocr.rapidocr_provider import RapidOCRProvider
from translate_pdf.shared.language.model.language import Language

PAGE_SIZE = 200
# The fake engine sees an image twice as large as the page.
IMAGE_SCALE = 2

Detection = tuple[list[list[float]], str, float]
FullOCR = Callable[[object], list[Detection]]


def _detection(
    text: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    scale: float = IMAGE_SCALE,
) -> Detection:
    """Return a detection for a box given in page points."""
    corners = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    return [[x * scale, y * scale] for x, y in corners], text, 0.9


COLUMNS = [_detection("left", 60, 20, 80, 120), _detection("right", 80, 20, 100, 120)]


class FakeRapidOCR:
    """Stand in for the two PyMuPDF4LLM modules that run RapidOCR."""

    def __init__(
        self, detections: Sequence[Detection], backend: str = "rapidocr"
    ) -> None:
        self.rapidocr_backend = backend
        self.detections = list(detections)
        self.languages: list[str | None] = []

    def full_ocr(
        self, image: object, language: str | None = None
    ) -> list[Detection]:
        self.languages.append(language)
        return self.detections

    def exec_ocr_full(
        self, page: pymupdf.Page, full_ocr: FullOCR, **kwargs: object
    ) -> None:
        side = PAGE_SIZE * IMAGE_SCALE
        full_ocr(SimpleNamespace(shape=(side, side, 3)))


def _fake_layout_extraction(
    provider: PyMuPDF4LLMProvider, page: pymupdf.Page, ocr_config: OCRConfig
) -> OcrResult:
    provider._run_configured_ocr(
        page, dpi=200, language=Language.JAPANESE, keep_ocr_text=False
    )
    return OcrResult(1, "layout text", [], True, native_fallback=True)


def _extract(
    monkeypatch: pytest.MonkeyPatch,
    engine: FakeRapidOCR,
    provider: RapidOCRProvider,
    native_text: str = "",
) -> OcrResult:
    monkeypatch.setattr(rapid_module, "import_module", lambda _: engine)
    monkeypatch.setattr(PyMuPDF4LLMProvider, "extract_page", _fake_layout_extraction)
    with pymupdf.open() as document:
        page = document.new_page(width=PAGE_SIZE, height=PAGE_SIZE)
        if native_text:
            page.insert_text((10, 180), native_text, fontsize=10)
        return provider.extract_page(page, OCRConfig(ocr_language=Language.JAPANESE))


def test_builds_a_vertical_page_from_the_detections(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = FakeRapidOCR([*COLUMNS, _detection("  ", 0, 0, 10, 10)])

    result = _extract(monkeypatch, engine, RapidOCRProvider())

    assert result.text == "rightleft\n"
    assert result.ocr_attempted
    assert not result.native_fallback
    (block,) = result.metadata
    assert block.text == "rightleft"
    assert block.font_family is None
    assert block.font_size == "20px"
    box = block.bounding_box
    assert (box.x, box.y, box.width, box.height) == (60, 20, 40, 100)


def test_keeps_the_layout_result_of_a_horizontal_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = FakeRapidOCR([_detection("horizontal line", 10, 10, 150, 30)])

    result = _extract(monkeypatch, engine, RapidOCRProvider())

    assert result.text == "layout text"


def test_forgets_the_detections_of_the_previous_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = RapidOCRProvider()
    _extract(monkeypatch, FakeRapidOCR(COLUMNS), provider)

    result = _extract(monkeypatch, FakeRapidOCR([]), provider)

    assert result.text == "layout text"


def test_keeps_native_text_that_ocr_did_not_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _extract(
        monkeypatch, FakeRapidOCR(COLUMNS), RapidOCRProvider(), "native footer"
    )

    assert result.text == "rightleft\nnative footer\n"


def test_drops_native_text_that_ocr_read_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    columns = [*COLUMNS, _detection("read again", 10, 170, 30, 195)]

    result = _extract(
        monkeypatch, FakeRapidOCR(columns), RapidOCRProvider(), "native footer"
    )

    assert "native footer" not in result.text
    assert "read again" in result.text


@pytest.mark.parametrize(
    ("backend", "language"),
    [("rapidocr", Language.JAPANESE.ocr_code), ("rapidocr_onnxruntime", None)],
)
def test_selects_the_recognition_language_only_where_supported(
    monkeypatch: pytest.MonkeyPatch, backend: str, language: str | None
) -> None:
    engine = FakeRapidOCR(COLUMNS, backend)

    _extract(monkeypatch, engine, RapidOCRProvider())

    assert engine.languages == [language]


def test_reads_each_column_once_through_the_real_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The real interface renders the page at the configured resolution.
    scale = OCRConfig().ocr_dpi.value / 72
    engine = FakeRapidOCR(
        [
            _detection("左の列です", 60, 20, 80, 160, scale=scale),
            _detection("中の列です", 80, 20, 100, 160, scale=scale),
            _detection("右の列です", 100, 20, 120, 160, scale=scale),
        ]
    )
    interface = import_module("pymupdf4llm.ocr.exec_ocr_interface")
    monkeypatch.setattr(
        rapid_module,
        "import_module",
        lambda name: interface if name.endswith("interface") else engine,
    )
    with pymupdf.open() as document:
        page = document.new_page(width=PAGE_SIZE, height=PAGE_SIZE)
        image = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 50, 50))
        image.clear_with(255)
        image.set_rect(pymupdf.IRect(0, 0, 25, 50), (0, 0, 0))
        page.insert_image(page.rect, pixmap=image)

        result = RapidOCRProvider().extract_page(
            page, OCRConfig(ocr_language=Language.JAPANESE)
        )

    assert [block.text for block in result.metadata] == [
        "右の列です中の列です左の列です"
    ]
    box = result.metadata[0].bounding_box
    assert (box.x, box.y, box.width, box.height) == pytest.approx(
        (60, 20, 60, 140), abs=1
    )


def test_detect_lines_returns_the_measured_lines_without_grouping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rapid_module, "import_module", lambda _: FakeRapidOCR(COLUMNS))
    provider = RapidOCRProvider()

    with pymupdf.open() as document:
        page = document.new_page(width=PAGE_SIZE, height=PAGE_SIZE)
        lines = provider.detect_lines(page, OCRConfig(ocr_language=Language.JAPANESE))

    assert [line["text"] for line in lines] == ["left", "right"]
    assert [tuple(round(value) for value in line["bbox"]) for line in lines] == [
        (60, 20, 80, 120),
        (80, 20, 100, 120),
    ]


class PrintingRapidOCR(FakeRapidOCR):
    """An engine that, like real OCR, prints what it read over the page it gets."""

    def __init__(self, detections: Sequence[Detection]) -> None:
        super().__init__(detections)
        self.pages: list[pymupdf.Page] = []

    def exec_ocr_full(
        self, page: pymupdf.Page, full_ocr: FullOCR, **kwargs: object
    ) -> None:
        self.pages.append(page)
        page.insert_text((10, 100), "printed by ocr", fontsize=10)
        super().exec_ocr_full(page, full_ocr, **kwargs)


def test_detect_lines_runs_on_a_copy_and_leaves_the_page_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = PrintingRapidOCR(COLUMNS)
    monkeypatch.setattr(rapid_module, "import_module", lambda _: engine)

    with pymupdf.open() as document:
        page = document.new_page(width=PAGE_SIZE, height=PAGE_SIZE)
        page.insert_text((10, 50), "original text", fontsize=10)
        before = page.get_text()

        lines = RapidOCRProvider().detect_lines(
            page, OCRConfig(ocr_language=Language.JAPANESE)
        )

        assert page.get_text() == before
        assert "printed by ocr" not in page.get_text()
        assert len(document) == 1

    assert len(engine.pages) == 1
    assert engine.pages[0] is not page
    assert [line["text"] for line in lines] == ["left", "right"]
