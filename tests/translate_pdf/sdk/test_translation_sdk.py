from collections.abc import Callable
from dataclasses import replace
from datetime import timedelta
from hashlib import sha256
from pathlib import Path
from typing import cast

import pytest

from translate_pdf.ocr2pdf.model.metadata import (
    BoundingBox,
    Ocr2PdfMetadata,
    PageMetadata,
    TextMetadata,
)
from translate_pdf.ocr2pdf.model.text_region_kind import TextRegionKind
from translate_pdf.sdk.v1 import PageText, TextBlock, TextEdit, TextExtraction
from translate_pdf.sdk.v1.model.sdk_config import SdkConfig
from translate_pdf.sdk.v1.utils import translation_sdk as sdk_module
from translate_pdf.sdk.v1.utils.translation_sdk import TranslationSDK
from translate_pdf.shared.config.database import DatabaseConfig
from translate_pdf.shared.database.model.constant import CACHE_USE_INTERVAL
from translate_pdf.shared.database.utils.cache_scope import (
    current_cache_scope,
    scope_digest,
)
from translate_pdf.shared.database.utils.connection_scope import (
    current_connection_provider,
)
from translate_pdf.shared.glossary.model.glossary_entry import GlossaryEntry
from translate_pdf.shared.glossary.model.glossary_term import GlossaryTerm
from translate_pdf.shared.glossary.model.glossary_term_kind import GlossaryTermKind
from translate_pdf.shared.language.model.language import Language
from translate_pdf.shared.litellm.model.llm_usage import LlmPurpose, LlmUsage
from translate_pdf.shared.litellm.utils.token_usage import (
    empty_token_usage,
    record_completion_usage,
)
from translate_pdf.shared.pdf.model.pdf_validation_error import PdfValidationError
from translate_pdf.shared.progress.model.run_event import (
    RunEvent,
    RunEventKind,
    RunStep,
)
from translate_pdf.shared.series.model.series import Series
from translate_pdf.shared.series.model.series_entry import SeriesEntry
from translate_pdf.shared.series.model.series_match import SeriesMatch
from translate_pdf.shared.series.model.series_match_source import SeriesMatchSource
from translate_pdf.text2pdf.model.manual_box import ManualBox
from translate_pdf.text2pdf.model.rendered_pdf import RenderedPdf
from translate_pdf.text2pdf.model.rendered_run import RenderedRun
from translate_pdf.text2pdf.model.run_page_selection import RunPageSelection
from translate_pdf.text2pdf.model.text2pdf_config import Text2PdfConfig
from translate_pdf.text2pdf.model.text2pdf_error import Text2PdfError
from translate_pdf.translate.model.metadata import (
    TextTranslationMetadata,
    TranslatedPageMetadata,
    TranslatedTextMetadata,
    TranslationMetadata,
)


def _ocr(success: bool = True) -> Ocr2PdfMetadata:
    return Ocr2PdfMetadata(1, 2, "fake", 0.0, success, False, "OK", [], [], empty_token_usage(), [])


def _translation() -> TranslationMetadata:
    return TranslationMetadata("model", "eng", "spa", 0.0, True, "OK", [], [], empty_token_usage(), 0, 0, [])


@pytest.fixture(autouse=True)
def _no_series(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sdk_module, "resolve_document_series", lambda *args: None)


def _sdk(config: SdkConfig | None = None) -> TranslationSDK:
    return TranslationSDK(DatabaseConfig("host", 5432, "db", "user", "secret"), config)


def test_prepare_input_bytes_and_path(tmp_path: Path) -> None:
    client = _sdk()
    staged = client._prepare_input(b"pdf", tmp_path, "nested/name.pdf")
    assert staged == tmp_path / "name.pdf"
    assert staged.read_bytes() == b"pdf"
    source = tmp_path / "source.pdf"
    source.write_bytes(b"pdf")
    assert client._prepare_input(source, tmp_path, None) == source.resolve()
    with pytest.raises(ValueError, match="only used"):
        client._prepare_input(source, tmp_path, "named.pdf")
    with pytest.raises(ValueError, match="end with .pdf"):
        client._prepare_input(b"pdf", tmp_path, "wrong.txt")


def test_prepare_input_rejects_oversized_bytes_before_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sdk_module, "MAX_PDF_SIZE_BYTES", 3)

    with pytest.raises(PdfValidationError, match="size limit"):
        _sdk()._prepare_input(b"four", tmp_path, None)

    assert list(tmp_path.iterdir()) == []


def test_translate_cache_hit_returns_cached_result(
    monkeypatch: pytest.MonkeyPatch, pdf_content: bytes
) -> None:
    monkeypatch.setattr(sdk_module, "build_final_pdf_cache_settings", lambda *args: {})
    monkeypatch.setattr(sdk_module, "hash_final_pdf_cache_settings", lambda _: "key")
    monkeypatch.setattr(sdk_module, "save_cached_pdf", lambda *args: None)
    monkeypatch.setattr(sdk_module, "load_cached_final_pdf", lambda _: RenderedPdf(pdf_content, 3))
    monkeypatch.setattr(sdk_module, "run_ocr2pdf_step", lambda *args, **kwargs: pytest.fail("OCR should not run"))

    result = _sdk().translate(pdf_content)

    assert result.content == pdf_content
    assert result.page_count == 3
    assert result.cache_hit


def test_translate_cache_hit_reports_the_pages_of_the_cached_pdf(
    monkeypatch: pytest.MonkeyPatch, pdf_content: bytes
) -> None:
    events: list[RunEvent] = []
    monkeypatch.setattr(sdk_module, "build_final_pdf_cache_settings", lambda *args: {})
    monkeypatch.setattr(sdk_module, "hash_final_pdf_cache_settings", lambda _: "key")
    monkeypatch.setattr(sdk_module, "load_cached_final_pdf", lambda _: RenderedPdf(pdf_content, 3))

    _sdk().translate(pdf_content, on_event=events.append)

    assert events == [
        RunEvent(
            RunEventKind.CACHE_HIT, completed_pages=3, cached_pages=3, total_pages=3
        )
    ]


def test_translate_adds_the_cache_scope_to_the_cache_key_only_when_set(
    monkeypatch: pytest.MonkeyPatch, pdf_content: bytes
) -> None:
    settings: list[dict[str, object]] = []
    monkeypatch.setattr(sdk_module, "build_final_pdf_cache_settings", lambda *args: {})
    monkeypatch.setattr(
        sdk_module,
        "hash_final_pdf_cache_settings",
        lambda value: settings.append(dict(value)) or "key",
    )
    monkeypatch.setattr(sdk_module, "load_cached_final_pdf", lambda _: RenderedPdf(pdf_content, 1))

    _sdk(SdkConfig(cache_scope="user-1")).translate(pdf_content)
    _sdk().translate(pdf_content)

    assert settings == [{"cache_scope": "user-1"}, {}]


def test_translate_keeps_the_cache_scope_active_only_while_steps_run(
    monkeypatch: pytest.MonkeyPatch, pdf_content: bytes
) -> None:
    digest = b"digest"
    seen: dict[str, bytes] = {}
    monkeypatch.setattr(sdk_module, "build_final_pdf_cache_settings", lambda *args: {})
    _patch_render(monkeypatch, pdf_content)
    monkeypatch.setattr(sdk_module, "load_cached_final_pdf", lambda _: None)
    client = _sdk(SdkConfig(cache_scope="user-1"))

    def run_ocr(*args: object) -> Ocr2PdfMetadata:
        seen["ocr"] = scope_digest(digest)
        return _ocr()

    def run_translation(*args: object) -> TranslationMetadata:
        seen["translation"] = scope_digest(digest)
        return _translation()

    monkeypatch.setattr(client, "_run_ocr", run_ocr)
    monkeypatch.setattr(client, "_run_translation", run_translation)

    client.translate(pdf_content)

    assert seen["ocr"] == seen["translation"]
    assert seen["ocr"] != digest
    assert scope_digest(digest) == digest


def test_translate_reports_selected_pages_by_their_source_number(
    monkeypatch: pytest.MonkeyPatch, pdf_content: bytes
) -> None:
    events: list[RunEvent] = []
    monkeypatch.setattr(sdk_module, "build_final_pdf_cache_settings", lambda *args: {})
    monkeypatch.setattr(sdk_module, "hash_final_pdf_cache_settings", lambda _: "key")
    monkeypatch.setattr(sdk_module, "load_cached_final_pdf", lambda _: None)
    monkeypatch.setattr(sdk_module, "save_cached_pdf", lambda *args: None)
    monkeypatch.setattr(sdk_module, "select_pdf_pages", lambda path, *args: path)
    client = _sdk(SdkConfig(pages=(16, 4)))
    monkeypatch.setattr(client, "_run_translation", lambda *args: _translation())

    def run_ocr(*args: object) -> Ocr2PdfMetadata:
        sdk_module.report_event(RunEvent(RunEventKind.PAGE_COMPLETED, page=1))
        sdk_module.report_event(RunEvent(RunEventKind.PAGE_COMPLETED, page=2))
        return _ocr()

    def render(*args: object, **kwargs: object) -> None:
        callback = cast(Callable[[RenderedPdf], None], kwargs["on_rendered_pdf"])
        callback(RenderedPdf(pdf_content, 2))

    monkeypatch.setattr(client, "_run_ocr", run_ocr)
    monkeypatch.setattr(sdk_module, "run_text2pdf_step", render)

    client.translate(pdf_content, on_event=events.append)

    assert [event.page for event in events if event.page is not None] == [4, 16]


def test_with_source_pages_maps_pages_and_passes_other_events_through() -> None:
    events: list[RunEvent] = []
    listener = sdk_module._with_source_pages(events.append, (16, 4, 16))
    assert listener is not None

    listener(RunEvent(RunEventKind.PAGE_COMPLETED, step=RunStep.OCR, page=1, completed_pages=1))
    listener(RunEvent(RunEventKind.PAGE_COMPLETED, step=RunStep.OCR, page=2, completed_pages=2))
    listener(RunEvent(RunEventKind.STEP_COMPLETED, step=RunStep.OCR, total_pages=2))

    assert events == [
        RunEvent(RunEventKind.PAGE_COMPLETED, step=RunStep.OCR, page=4, completed_pages=1),
        RunEvent(RunEventKind.PAGE_COMPLETED, step=RunStep.OCR, page=16, completed_pages=2),
        RunEvent(RunEventKind.STEP_COMPLETED, step=RunStep.OCR, total_pages=2),
    ]


def test_with_source_pages_keeps_the_listener_without_pages_or_a_listener() -> None:
    def listener(event: RunEvent) -> None:
        del event

    assert sdk_module._with_source_pages(listener, None) is listener
    assert sdk_module._with_source_pages(None, (4, 16)) is None
    assert sdk_module._with_source_pages(None, None) is None


def test_translate_generates_and_persists_pdf(
    monkeypatch: pytest.MonkeyPatch, pdf_content: bytes
) -> None:
    monkeypatch.setattr(sdk_module, "build_final_pdf_cache_settings", lambda *args: {"setting": 1})
    monkeypatch.setattr(sdk_module, "hash_final_pdf_cache_settings", lambda _: "key")
    monkeypatch.setattr(sdk_module, "load_cached_final_pdf", lambda _: None)
    monkeypatch.setattr(sdk_module, "save_cached_pdf", lambda *args: None)
    client = _sdk()
    monkeypatch.setattr(client, "_run_ocr", lambda *args: _ocr())
    monkeypatch.setattr(client, "_run_translation", lambda *args: _translation())

    def render(*args: object, **kwargs: object) -> None:
        callback = cast(Callable[[RenderedPdf], None], kwargs["on_rendered_pdf"])
        callback(RenderedPdf(pdf_content, 2))

    monkeypatch.setattr(sdk_module, "run_text2pdf_step", render)
    result = client.translate(pdf_content)

    assert result.content == pdf_content
    assert result.page_count == 2
    assert result.cache_hit is False


def test_translate_requires_artifact_directory_when_retaining_steps() -> None:
    client = _sdk()
    with pytest.raises(ValueError, match="artifact_directory"):
        client.translate(b"%PDF-1", write_artifacts=True)


def test_translate_returns_rendered_pdf_from_renderer_callback(
    monkeypatch: pytest.MonkeyPatch, pdf_content: bytes
) -> None:
    config = SdkConfig(no_cache=True)
    client = _sdk(config)
    monkeypatch.setattr(client, "_run_ocr", lambda *args: _ocr())
    monkeypatch.setattr(client, "_run_translation", lambda *args: _translation())
    monkeypatch.setattr(sdk_module, "build_final_pdf_cache_settings", lambda *args: {})
    monkeypatch.setattr(sdk_module, "hash_final_pdf_cache_settings", lambda _: "key")
    monkeypatch.setattr(sdk_module, "save_cached_pdf", lambda *args: None)

    def render(*args: object, **kwargs: object) -> None:
        callback = cast(Callable[[RenderedPdf], None], kwargs["on_rendered_pdf"])
        callback(RenderedPdf(pdf_content, 1))

    monkeypatch.setattr(sdk_module, "run_text2pdf_step", render)

    assert client.translate(pdf_content).content == pdf_content


def test_ocr_and_translation_helpers(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    client = _sdk()
    monkeypatch.setattr(sdk_module.OcrProviderFactory, "create", lambda *args: "ocr")
    monkeypatch.setattr(sdk_module, "run_ocr2pdf_step", lambda *args, **kwargs: _ocr())
    from translate_pdf.shared.file_context.model.file_context import FileContext
    context = FileContext("doc", tmp_path / "source.pdf", tmp_path)
    assert client._run_ocr(context, tmp_path, {}, False).success

    monkeypatch.setattr(sdk_module.TranslationProviderFactory, "create", lambda *args: "translator")
    monkeypatch.setattr(sdk_module, "run_translate_step", lambda *args, **kwargs: _translation())
    assert client._run_translation(_ocr(), tmp_path, False).success
    monkeypatch.setattr(sdk_module, "run_ocr2pdf_step", lambda *args, **kwargs: _ocr(False))
    with pytest.raises(RuntimeError, match="OCR step failed"):
        client._run_ocr(context, tmp_path, {}, False)


@pytest.mark.parametrize("skip_translation", [False, True])
def test_translate_redraws_unchanged_text_only_when_translation_is_skipped(
    monkeypatch: pytest.MonkeyPatch, pdf_content: bytes, skip_translation: bool
) -> None:
    client = _sdk(SdkConfig(no_cache=True, skip_translation=skip_translation))
    monkeypatch.setattr(client, "_run_ocr", lambda *args: _ocr())
    monkeypatch.setattr(client, "_run_translation", lambda *args: _translation())
    monkeypatch.setattr(sdk_module, "build_final_pdf_cache_settings", lambda *args: {})
    monkeypatch.setattr(sdk_module, "hash_final_pdf_cache_settings", lambda _: "key")
    monkeypatch.setattr(sdk_module, "save_cached_pdf", lambda *args: None)
    received: list[bool] = []

    def render(*args: object, **kwargs: object) -> None:
        received.append(cast(Text2PdfConfig, args[1]).redraw_unchanged)
        callback = cast(Callable[[RenderedPdf], None], kwargs["on_rendered_pdf"])
        callback(RenderedPdf(pdf_content, 1))

    monkeypatch.setattr(sdk_module, "run_text2pdf_step", render)

    client.translate(pdf_content)

    assert received == [skip_translation]


@pytest.mark.parametrize("skip_translation", [False, True])
def test_run_translation_passes_the_skip_setting_to_the_step(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, skip_translation: bool
) -> None:
    client = _sdk(SdkConfig(skip_translation=skip_translation))
    received: list[object] = []
    monkeypatch.setattr(sdk_module.TranslationProviderFactory, "create", lambda *args: "translator")
    monkeypatch.setattr(
        sdk_module,
        "run_translate_step",
        lambda *args, **kwargs: received.append(kwargs["skip_translation"]) or _translation(),
    )

    client._run_translation(_ocr(), tmp_path, False)

    assert received == [skip_translation]


ONE_PIECE = Series(1, "One Piece")


def _ocr_with_logo(text: str) -> Ocr2PdfMetadata:
    logo = TextMetadata(text, None, "40px", BoundingBox(0, 0, 100, 40), TextRegionKind.LOGO)
    speech = TextMetadata("ルフィ", None, "20px", BoundingBox(0, 50, 40, 100))
    return replace(_ocr(), data=[PageMetadata(1, [logo, speech])])


def _patch_render(monkeypatch: pytest.MonkeyPatch, pdf_content: bytes) -> None:
    monkeypatch.setattr(sdk_module, "hash_final_pdf_cache_settings", lambda _: "key")
    monkeypatch.setattr(sdk_module, "save_cached_pdf", lambda *args: None)

    def render(*args: object, **kwargs: object) -> None:
        callback = cast(Callable[[RenderedPdf], None], kwargs["on_rendered_pdf"])
        callback(RenderedPdf(pdf_content, 1))

    monkeypatch.setattr(sdk_module, "run_text2pdf_step", render)


def test_translate_uses_the_series_glossary(
    monkeypatch: pytest.MonkeyPatch, pdf_content: bytes
) -> None:
    match = SeriesMatch(ONE_PIECE, SeriesMatchSource.FILENAME, 1.0)
    term = GlossaryTerm("エルバフ", "Elbaf", GlossaryTermKind.PLACE)
    settings: list[dict[str, object]] = []
    assigned: list[tuple[int, SeriesMatch]] = []
    glossaries: list[object] = []
    ocr_terms: list[object] = []

    def cache_settings(*args: object) -> dict[str, object]:
        result: dict[str, object] = {}
        settings.append(result)
        return result

    monkeypatch.setattr(sdk_module, "resolve_document_series", lambda *args: match)
    monkeypatch.setattr(sdk_module, "load_glossary_terms", lambda *args: (term,))
    monkeypatch.setattr(sdk_module, "load_glossary_source_terms", lambda *args: ("エルバフ",))
    monkeypatch.setattr(sdk_module, "build_final_pdf_cache_settings", cache_settings)
    monkeypatch.setattr(
        sdk_module, "assign_document_series", lambda *args: assigned.append(args)
    )
    _patch_render(monkeypatch, pdf_content)
    client = _sdk(SdkConfig(no_cache=True))
    monkeypatch.setattr(
        client, "_run_ocr", lambda *args: ocr_terms.append(args[-1]) or _ocr()
    )
    monkeypatch.setattr(
        client, "_run_translation", lambda *args: glossaries.append(args[-1]) or _translation()
    )

    assert client.translate(pdf_content).content == pdf_content
    assert set(cast(dict[str, str], settings[0]["glossary"])) == {"translation", "ocr"}
    assert ocr_terms == [("エルバフ",)]
    assert glossaries == [(term,)]
    assert assigned == [(2, match)]


def test_translate_identifies_the_series_from_title_logos(
    monkeypatch: pytest.MonkeyPatch, pdf_content: bytes
) -> None:
    match = SeriesMatch(ONE_PIECE, SeriesMatchSource.PAGE, 1.0)
    logos: list[list[str]] = []
    assigned: list[tuple[int, SeriesMatch]] = []
    monkeypatch.setattr(sdk_module, "build_final_pdf_cache_settings", lambda *args: {})
    monkeypatch.setattr(sdk_module, "load_glossary_terms", lambda *args: ())
    monkeypatch.setattr(
        sdk_module,
        "match_series_from_page_text",
        lambda texts: logos.append(list(texts)) or match,
    )
    monkeypatch.setattr(
        sdk_module, "assign_document_series", lambda *args: assigned.append(args)
    )
    _patch_render(monkeypatch, pdf_content)
    client = _sdk(SdkConfig(no_cache=True))
    monkeypatch.setattr(client, "_run_ocr", lambda *args: _ocr_with_logo("ONE PIECE"))
    monkeypatch.setattr(client, "_run_translation", lambda *args: _translation())

    client.translate(pdf_content)

    assert logos == [["ONE PIECE"]]
    assert assigned == [(2, match)]


def test_translate_does_not_guess_the_series_when_told_not_to(
    monkeypatch: pytest.MonkeyPatch, pdf_content: bytes
) -> None:
    settings: list[dict[str, object]] = []
    monkeypatch.setattr(
        sdk_module, "resolve_document_series", lambda *args: pytest.fail("guessed")
    )
    monkeypatch.setattr(
        sdk_module, "match_series_from_page_text", lambda texts: pytest.fail("guessed")
    )
    monkeypatch.setattr(
        sdk_module, "assign_document_series", lambda *args: pytest.fail("assigned")
    )
    monkeypatch.setattr(sdk_module, "build_final_pdf_cache_settings", lambda *args: {})
    _patch_render(monkeypatch, pdf_content)
    monkeypatch.setattr(
        sdk_module,
        "hash_final_pdf_cache_settings",
        lambda value: settings.append(value) or "key",
    )
    client = _sdk(SdkConfig(no_cache=True, guess_series=False))
    monkeypatch.setattr(client, "_run_ocr", lambda *args: _ocr_with_logo("ONE PIECE"))
    monkeypatch.setattr(client, "_run_translation", lambda *args: _translation())

    client.translate(pdf_content)

    # A key of its own, so it never returns a PDF made with a guessed glossary.
    assert settings == [{"guess_series": False}]


def test_translate_uses_a_named_series_without_guessing(
    monkeypatch: pytest.MonkeyPatch, pdf_content: bytes
) -> None:
    match = SeriesMatch(ONE_PIECE, SeriesMatchSource.EXPLICIT, 1.0)
    titles: list[object] = []
    assigned: list[tuple[int, SeriesMatch]] = []
    monkeypatch.setattr(
        sdk_module, "resolve_document_series", lambda *args: titles.append(args[1]) or match
    )
    monkeypatch.setattr(sdk_module, "load_glossary_terms", lambda *args: ())
    monkeypatch.setattr(sdk_module, "load_glossary_source_terms", lambda *args: ())
    monkeypatch.setattr(sdk_module, "build_final_pdf_cache_settings", lambda *args: {})
    monkeypatch.setattr(
        sdk_module, "assign_document_series", lambda *args: assigned.append(args)
    )
    _patch_render(monkeypatch, pdf_content)
    client = _sdk(SdkConfig(no_cache=True, series="One Piece", guess_series=False))
    monkeypatch.setattr(client, "_run_ocr", lambda *args: _ocr())
    monkeypatch.setattr(client, "_run_translation", lambda *args: _translation())

    client.translate(pdf_content)

    assert titles == ["One Piece"]
    assert assigned == [(2, match)]


def test_glossaries_are_skipped_without_translation(monkeypatch: pytest.MonkeyPatch) -> None:
    match = SeriesMatch(ONE_PIECE, SeriesMatchSource.EXPLICIT, 1.0)
    monkeypatch.setattr(sdk_module, "load_glossary_terms", lambda *args: pytest.fail("loaded"))
    client = _sdk(SdkConfig(skip_translation=True))

    assert client._load_glossary(match) == ()
    assert client._load_glossary(None) == ()
    assert client._load_ocr_terms(None) == ()


def test_list_series_and_glossary_terms(monkeypatch: pytest.MonkeyPatch) -> None:
    series = SeriesEntry("One Piece", ("ワンピース",), 1)
    term = GlossaryEntry("jpn", "エルバフ", GlossaryTermKind.PLACE, {"spa": "Elbaf"})
    pages: list[tuple[object, ...]] = []
    monkeypatch.setattr(sdk_module, "list_series", lambda: [ONE_PIECE])
    monkeypatch.setattr(
        sdk_module, "list_series_entries", lambda *args: pages.append(args) or [series]
    )
    monkeypatch.setattr(
        sdk_module, "list_glossary_entries", lambda *args: pages.append(args) or [term]
    )
    client = _sdk()

    assert client.list_series("one", 10, 20) == (series,)
    assert client.list_glossary_terms("one piece", offset=5) == (term,)
    assert client.list_glossary_terms("Kaiju No. 8") is None
    assert pages == [("one", 10, 20), (1, None, 50, 5)]


@pytest.mark.parametrize(
    ("limit", "offset", "message"), [(0, 0, "at least 1"), (1, -1, "not be negative")]
)
def test_lists_reject_bad_pages(limit: int, offset: int, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _sdk().list_series(limit=limit, offset=offset)
    with pytest.raises(ValueError, match=message):
        _sdk().list_glossary_terms("One Piece", limit=limit, offset=offset)


def test_save_series_and_glossary_terms(monkeypatch: pytest.MonkeyPatch) -> None:
    stored: list[tuple[object, ...]] = []
    terms: list[tuple[object, ...]] = []
    monkeypatch.setattr(
        sdk_module, "store_series", lambda *args: stored.append(args) or Series(5, str(args[0]))
    )
    monkeypatch.setattr(sdk_module, "list_series", lambda: [ONE_PIECE])
    monkeypatch.setattr(sdk_module, "save_glossary_term", lambda *args: terms.append(args))
    client = _sdk()

    client.save_series("One Piece", ["ワンピース"])
    client.save_glossary_term(
        "one piece", Language.JAPANESE, "エルバフ", {Language.SPANISH: "Elbaf"}
    )
    client.save_glossary_term(
        "Kaiju No. 8",
        Language.JAPANESE,
        "怪獣",
        {Language.SPANISH: "Kaiju"},
        GlossaryTermKind.OTHER,
    )

    assert stored == [("One Piece", ["ワンピース"]), ("Kaiju No. 8",)]
    assert terms == [
        (1, "jpn", "エルバフ", {"spa": "Elbaf"}, GlossaryTermKind.OTHER),
        (5, "jpn", "怪獣", {"spa": "Kaiju"}, GlossaryTermKind.OTHER),
    ]


def test_translate_selects_the_configured_pages(
    monkeypatch: pytest.MonkeyPatch, pdf_content: bytes
) -> None:
    selected: list[tuple[int, ...]] = []
    cache_pages: list[object] = []
    original_select = sdk_module.select_pdf_pages

    def select(source: Path, pages: tuple[int, ...], destination: Path) -> Path:
        selected.append(pages)
        return original_select(source, pages, destination)

    monkeypatch.setattr(sdk_module, "select_pdf_pages", select)
    monkeypatch.setattr(
        sdk_module,
        "build_final_pdf_cache_settings",
        lambda *args: cache_pages.append(args[2]) or {},
    )
    _patch_render(monkeypatch, pdf_content)
    client = _sdk(SdkConfig(no_cache=True, pages=(1,)))
    monkeypatch.setattr(client, "_run_ocr", lambda *args: _ocr())
    monkeypatch.setattr(client, "_run_translation", lambda *args: _translation())

    assert client.translate(pdf_content).content == pdf_content
    assert selected == [(1,)]
    assert cache_pages == [(1,)]


def test_load_pdf_returns_stored_bytes_or_none(monkeypatch: pytest.MonkeyPatch) -> None:
    stored = {"key": RenderedPdf(b"pdf", 1)}
    monkeypatch.setattr(sdk_module, "load_cached_final_pdf", stored.get)
    client = _sdk()

    assert client.load_pdf("key") == b"pdf"
    assert client.load_pdf("missing") is None


def test_delete_cache_scope_deletes_with_the_sdk_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deleted: list[tuple[str, object]] = []
    monkeypatch.setattr(
        sdk_module,
        "delete_cached_results",
        lambda scope: deleted.append((scope, current_connection_provider())),
    )
    client = _sdk()

    client.delete_cache_scope("user-1")

    assert deleted == [("user-1", client._connection_provider)]
    assert current_connection_provider() is None


def test_delete_unused_cache_deletes_with_the_sdk_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deleted: list[tuple[timedelta, object]] = []

    def delete_unused(unused_for: timedelta) -> int:
        deleted.append((unused_for, current_connection_provider()))
        return 4

    monkeypatch.setattr(sdk_module, "delete_unused_results", delete_unused)
    client = _sdk()

    assert client.delete_unused_cache(timedelta(days=90)) == 4

    assert deleted == [(timedelta(days=90), client._connection_provider)]
    assert current_connection_provider() is None


@pytest.mark.parametrize(
    "unused_for", [timedelta(0), timedelta(hours=1), CACHE_USE_INTERVAL]
)
def test_delete_unused_cache_refuses_a_day_or_less(
    monkeypatch: pytest.MonkeyPatch, unused_for: timedelta
) -> None:
    deleted: list[timedelta] = []

    def delete_unused(age: timedelta) -> int:
        deleted.append(age)
        return 0

    monkeypatch.setattr(sdk_module, "delete_unused_results", delete_unused)

    with pytest.raises(ValueError, match="more than a day"):
        _sdk().delete_unused_cache(unused_for)

    assert deleted == []


def _read_run() -> Ocr2PdfMetadata:
    """The OCR result of a PDF whose second page is empty."""
    box = BoundingBox(1, 2, 3, 4)
    lines = [
        TextMetadata("Hello <b>you</b>", None, "9px", box, TextRegionKind.HEADING),
        TextMetadata("Bye", None, "9px", box, TextRegionKind.PARAGRAPH),
    ]
    return replace(_ocr(), data=[PageMetadata(1, lines), PageMetadata(2, [])])


def _patch_ocr_step(
    monkeypatch: pytest.MonkeyPatch, cached_pages: int | None = 1
) -> list[tuple[tuple[object, ...], dict[str, object], bytes]]:
    """Stand in for the OCR step, and fail when anything of a translation runs."""
    calls: list[tuple[tuple[object, ...], dict[str, object], bytes]] = []

    def run_ocr(*args: object, **kwargs: object) -> Ocr2PdfMetadata:
        calls.append((args, kwargs, scope_digest(b"digest")))
        sdk_module.report_event(RunEvent(RunEventKind.PAGE_COMPLETED, page=2))
        sdk_module.report_event(
            RunEvent(RunEventKind.STEP_COMPLETED, cached_pages=cached_pages)
        )
        return _read_run()

    monkeypatch.setattr(sdk_module.OcrProviderFactory, "create", lambda *args: args)
    monkeypatch.setattr(sdk_module, "run_ocr2pdf_step", run_ocr)
    for name in (
        "load_cached_final_pdf",
        "save_cached_pdf",
        "run_translate_step",
        "run_text2pdf_step",
        "match_series_from_page_text",
    ):
        monkeypatch.setattr(sdk_module, name, lambda *args, **kwargs: pytest.fail("Only OCR runs"))
    return calls


def test_extract_text_returns_every_selected_page_by_its_source_number(
    monkeypatch: pytest.MonkeyPatch, pdf_content: bytes
) -> None:
    calls = _patch_ocr_step(monkeypatch)
    monkeypatch.setattr(sdk_module, "select_pdf_pages", lambda path, *args: path)
    monkeypatch.setattr(
        sdk_module, "resolve_document_series", lambda *args: pytest.fail("No guessing")
    )
    events: list[RunEvent] = []
    config = SdkConfig(pages=(16, 4), cache_scope="user-1", no_cache=True)

    result = _sdk(config).extract_text(pdf_content, file_name="a.pdf", on_event=events.append)

    assert result == TextExtraction((PageText(4, "Hello you\n\nBye"), PageText(16, "")), 1, 1)
    assert [(event.kind, event.page) for event in events] == [
        (RunEventKind.PAGE_COMPLETED, 16),
        (RunEventKind.STEP_COMPLETED, None),
    ]
    [(args, kwargs, digest)] = calls
    assert args[1:] == (config.ocr, (config.ocr_provider, config.ocr.llm_ocr, ()))
    assert digest != b"digest"
    assert kwargs["no_cache"] is True
    assert kwargs["write_artifacts"] is False
    summary = cast(dict[str, object], kwargs["app_config_summary"])
    assert summary["document"]["name"] == "a"
    assert not {"translation", "text2pdf"} & summary.keys()


def test_extract_text_reads_with_the_names_of_the_configured_series(
    monkeypatch: pytest.MonkeyPatch, pdf_content: bytes
) -> None:
    calls = _patch_ocr_step(monkeypatch, cached_pages=None)
    match = SeriesMatch(ONE_PIECE, SeriesMatchSource.EXPLICIT, 1.0)
    titles: list[object] = []
    assigned: list[tuple[int, SeriesMatch]] = []
    monkeypatch.setattr(
        sdk_module, "resolve_document_series", lambda *args: titles.append(args[1]) or match
    )
    monkeypatch.setattr(sdk_module, "load_glossary_source_terms", lambda *args: ("エルバフ",))
    monkeypatch.setattr(
        sdk_module, "assign_document_series", lambda *args: assigned.append(args)
    )

    result = _sdk(SdkConfig(series="One Piece")).extract_text(pdf_content)

    assert [page.page for page in result.pages] == [1, 2]
    assert result.cached_pages == 0
    assert titles == ["One Piece"]
    assert assigned == [(2, match)]
    assert calls[0][1]["glossary_terms"] == ("エルバフ",)


def _span(source: str, translation: str) -> TranslatedTextMetadata:
    return TranslatedTextMetadata(
        TextTranslationMetadata(source, translation), None, "9px", BoundingBox(1, 2, 3, 4)
    )


def _edited_run(
    source: bytes, selected: tuple[int, ...] | None = (4, 6)
) -> RenderedRun:
    """A run that read source pages 4 and 6 as its pages 1 and 2."""
    ocr = replace(
        _ocr(),
        data=[
            PageMetadata(page, [TextMetadata("Hello", None, "9px", BoundingBox(1, 2, 3, 4))])
            for page in (1, 2)
        ],
    )
    translation = replace(
        _translation(),
        data=[
            TranslatedPageMetadata(1, [_span("Hello", "Hola"), _span("Bye", "Adiós")]),
            TranslatedPageMetadata(2, [_span("Yes", "Sí")]),
        ],
    )
    return RenderedRun(9, sha256(source).hexdigest(), False, RunPageSelection(selected), ocr, translation)


def test_load_text_blocks_by_source_page(monkeypatch: pytest.MonkeyPatch) -> None:
    run = _edited_run(b"")
    asked: list[tuple[str, int | None]] = []

    def load(key: str, page: int | None) -> tuple[RunPageSelection, TranslationMetadata] | None:
        asked.append((key, page))
        return None if key == "missing" else (run.pages, run.translation)

    monkeypatch.setattr(sdk_module, "load_rendered_translation", load)
    client = _sdk()

    assert client.load_text_blocks("missing") is None
    assert client.load_text_blocks("key", 6) == (
        TextBlock(4, 0, "Hello", "Hola", 1, 2, 3, 4),
        TextBlock(4, 1, "Bye", "Adiós", 1, 2, 3, 4),
        TextBlock(6, 0, "Yes", "Sí", 1, 2, 3, 4),
    )
    assert asked == [("missing", None), ("key", 6)]


class _Renderer:
    """Stand in for the renderer, and remember what it was asked to draw."""

    def __init__(self, content: bytes, failure: Exception | None = None) -> None:
        self.content = content
        self.failure = failure
        self.translations: list[TranslationMetadata] = []
        self.ocr_pages: list[list[int]] = []
        self.redraw_unchanged: list[bool] = []
        self.manual_boxes: list[dict[int, list[ManualBox]]] = []

    def __call__(self, *args: object, **kwargs: object) -> RenderedPdf:
        ocr = cast(Ocr2PdfMetadata, args[2])
        translation = cast(TranslationMetadata, args[3])
        config = cast(Text2PdfConfig, args[4])
        self.ocr_pages.append([page.page for page in ocr.data])
        self.translations.append(translation)
        self.redraw_unchanged.append(config.redraw_unchanged)
        self.manual_boxes.append(cast(dict[int, list[ManualBox]], kwargs["manual_boxes"]))
        on_page_plan = cast(Callable[[int, object], None], kwargs["on_page_plan"])
        for page in translation.data:
            record_completion_usage(None, LlmPurpose.LAYOUT)
            on_page_plan(page.page, None)
        if self.failure is not None:
            raise self.failure
        return RenderedPdf(self.content, 2)


def _patch_rendering(
    monkeypatch: pytest.MonkeyPatch,
    run: RenderedRun | None,
    renderer: _Renderer,
    stored: RenderedPdf | None = None,
) -> list[tuple[int, ...]]:
    selected: list[tuple[int, ...]] = []
    monkeypatch.setattr(sdk_module, "load_rendered_run", lambda key: run)
    monkeypatch.setattr(sdk_module, "load_cached_final_pdf", lambda key: stored)
    monkeypatch.setattr(
        sdk_module,
        "select_pdf_pages",
        lambda path, pages, destination: selected.append(pages) or path,
    )
    monkeypatch.setattr(sdk_module, "render_translated_pdf", renderer)
    monkeypatch.setattr(sdk_module, "save_cached_pdf", lambda *args: pytest.fail("Nothing is stored"))
    return selected


def test_render_pdf_draws_every_page_with_the_edits(
    monkeypatch: pytest.MonkeyPatch, pdf_content: bytes
) -> None:
    renderer = _Renderer(b"%PDF-all")
    selected = _patch_rendering(monkeypatch, _edited_run(pdf_content), renderer)
    monkeypatch.setattr(sdk_module, "replace_pages", lambda *args: pytest.fail("Nothing to splice"))
    events: list[RunEvent] = []

    result = _sdk().render_pdf(
        pdf_content, "key", [TextEdit(4, 1, "Bye", "Chao")], on_event=events.append
    )

    assert result == RenderedPdf(b"%PDF-all", 2)
    assert selected == [(4, 6)]
    assert [span.translation.translation for span in renderer.translations[0].data[0].text] == [
        "Hola",
        "Chao",
    ]
    assert renderer.ocr_pages == [[1, 2]]
    assert renderer.redraw_unchanged == [False]
    assert renderer.manual_boxes == [{}]
    assert [(event.kind, event.page, event.total_pages) for event in events] == [
        (RunEventKind.STEP_STARTED, None, 2),
        (RunEventKind.PAGE_COMPLETED, 4, 2),
        (RunEventKind.PAGE_COMPLETED, 6, 2),
        (RunEventKind.STEP_COMPLETED, None, 2),
    ]
    assert {event.step for event in events} == {RunStep.RENDERING}
    assert [[used.calls for used in event.token_usage] for event in events] == [[], [1], [2], [2]]
    assert events[-1].token_usage == (LlmUsage(LlmPurpose.LAYOUT, 0, 0, 2, 0),)


def test_render_pdf_maps_manual_box_edits_to_step_pages(
    monkeypatch: pytest.MonkeyPatch, pdf_content: bytes
) -> None:
    run = _edited_run(pdf_content)
    run.translation.data[1].text[0] = replace(
        run.translation.data[1].text[0], font_family="Times-Bold"
    )
    renderer = _Renderer(b"%PDF")
    _patch_rendering(monkeypatch, run, renderer)
    edits = [
        TextEdit(
            4,
            0,
            "Hello",
            "Qué tal",
            bbox=(12, 14, 108, 40),
            background_enabled=False,
            background_opacity=0,
            text_opacity=0.5,
            font_size=18,
        ),
        TextEdit(6, None, "", "Nueva caja", bbox=(20, 30, 80, 20)),
        TextEdit(6, 0, "Yes", "Sí", show_original=True),
        TextEdit(4, 1, "Bye", "Chao", background_color="#ab3212"),
    ]

    _sdk().render_pdf(pdf_content, "key", edits)

    assert renderer.manual_boxes == [
        {
            1: [
                ManualBox(0, BoundingBox(12, 14, 108, 40), "Qué tal", None, 0, 0.5, 18, ""),
                ManualBox(1, BoundingBox(1, 2, 3, 4), "Chao", "#ab3212", 1, 1, 9, ""),
            ],
            2: [
                ManualBox(None, BoundingBox(20, 30, 80, 20), "Nueva caja", "#ffffff", 1, 1, 12, ""),
                ManualBox(0, BoundingBox(1, 2, 3, 4), "Sí", "#ffffff", 1, 1, 9, "Times-Bold", True),
            ],
        }
    ]
    assert [len(page.text) for page in renderer.translations[0].data] == [2, 1]


@pytest.mark.parametrize(("selected", "page"), [((4, 6), 5), (None, 3)])
def test_render_pdf_rejects_new_boxes_on_untranslated_pages(
    monkeypatch: pytest.MonkeyPatch,
    pdf_content: bytes,
    selected: tuple[int, ...] | None,
    page: int,
) -> None:
    renderer = _Renderer(b"%PDF")
    _patch_rendering(monkeypatch, _edited_run(pdf_content, selected), renderer)
    edit = TextEdit(page, None, "", "Nueva caja", bbox=(20, 30, 80, 20))

    with pytest.raises(ValueError, match=f"No translation for page {page}"):
        _sdk().render_pdf(pdf_content, "key", [edit])

    assert renderer.translations == []


def test_render_pdf_splices_chosen_pages_into_the_stored_pdf(
    monkeypatch: pytest.MonkeyPatch, pdf_content: bytes
) -> None:
    renderer = _Renderer(b"%PDF-page")
    _patch_rendering(monkeypatch, _edited_run(pdf_content), renderer, RenderedPdf(b"%PDF-stored", 2))
    spliced: list[tuple[bytes, bytes, set[int]]] = []
    monkeypatch.setattr(
        sdk_module,
        "replace_pages",
        lambda base, rendered, pages: spliced.append((base, rendered, pages))
        or RenderedPdf(b"%PDF-both", 2),
    )
    events: list[RunEvent] = []

    result = _sdk().render_pdf(pdf_content, "key", pages=[6], on_event=events.append)

    assert result == RenderedPdf(b"%PDF-both", 2)
    assert spliced == [(b"%PDF-stored", b"%PDF-page", {2})]
    assert renderer.ocr_pages == [[2]]
    assert [page.page for page in renderer.translations[0].data] == [2]
    assert events[0].total_pages == 1


def test_render_pdf_splices_into_a_given_pdf_and_redraws_when_not_translating(
    monkeypatch: pytest.MonkeyPatch, pdf_content: bytes
) -> None:
    renderer = _Renderer(b"%PDF-page")
    selected = _patch_rendering(monkeypatch, _edited_run(pdf_content, None), renderer)
    monkeypatch.setattr(
        sdk_module,
        "load_cached_final_pdf",
        lambda key: pytest.fail("The given PDF is used"),
    )
    monkeypatch.setattr(
        sdk_module, "replace_pages", lambda base, rendered, pages: RenderedPdf(base, 2)
    )

    result = _sdk(SdkConfig(skip_translation=True)).render_pdf(
        pdf_content, "key", pages=[1], base_pdf=b"%PDF-mine"
    )

    assert result.content == b"%PDF-mine"
    assert selected == []
    assert renderer.redraw_unchanged == [True]


def test_render_pdf_edits_the_plain_text_of_a_document(
    monkeypatch: pytest.MonkeyPatch, pdf_content: bytes
) -> None:
    run = _edited_run(pdf_content, None)
    marked = replace(
        run.translation,
        data=[
            TranslatedPageMetadata(1, [_span("H<sub>2</sub>O", "Agua H<sub>2</sub>O")]),
            run.translation.data[1],
        ],
    )
    renderer = _Renderer(b"%PDF")
    _patch_rendering(monkeypatch, replace(run, has_marks=True, translation=marked), renderer)

    _sdk().render_pdf(pdf_content, "key", [TextEdit(1, 0, "H2O", "El agua H2O")])

    drawn = renderer.translations[0].data[0].text[0].translation.translation
    assert drawn == "El agua H<sub>2</sub>O"


def test_stored_pdfs_are_read_with_the_scope_of_the_client(
    monkeypatch: pytest.MonkeyPatch, pdf_content: bytes
) -> None:
    scopes: list[str | None] = []

    def missing(*args: object) -> None:
        scopes.append(current_cache_scope())

    for name in ("load_cached_final_pdf", "load_rendered_translation", "load_rendered_run"):
        monkeypatch.setattr(sdk_module, name, missing)

    for client in (_sdk(SdkConfig(cache_scope="user-1")), _sdk()):
        assert client.load_pdf("key") is None
        assert client.load_text_blocks("key") is None
        with pytest.raises(LookupError):
            client.render_pdf(pdf_content, "key")

    assert scopes == ["user-1"] * 3 + [None] * 3


def test_render_pdf_refuses_another_source_pdf(
    monkeypatch: pytest.MonkeyPatch, pdf_content: bytes
) -> None:
    renderer = _Renderer(b"%PDF")
    _patch_rendering(monkeypatch, _edited_run(b"another PDF"), renderer)

    with pytest.raises(ValueError, match="not the one that was translated"):
        _sdk().render_pdf(pdf_content, "key")

    assert renderer.translations == []


def test_render_pdf_without_a_stored_pdf(
    monkeypatch: pytest.MonkeyPatch, pdf_content: bytes
) -> None:
    _patch_rendering(monkeypatch, None, _Renderer(b"%PDF"))
    with pytest.raises(LookupError):
        _sdk().render_pdf(pdf_content, "key")

    _patch_rendering(monkeypatch, _edited_run(pdf_content), _Renderer(b"%PDF"), None)
    with pytest.raises(LookupError):
        _sdk().render_pdf(pdf_content, "key", pages=[4])


@pytest.mark.parametrize(
    ("edits", "pages", "message"),
    [
        ([TextEdit(5, 0, "Hello", "x")], None, "does not exist on page 5"),
        ([TextEdit(4, 2, "Hello", "x")], None, "does not exist on page 4"),
        ([TextEdit(4, 0, "Hallo", "x")], None, "does not exist on page 4"),
        ([], [], "must not be empty"),
        ([], [5], "did not translate page 5"),
    ],
)
def test_render_pdf_refuses_unknown_blocks_and_pages(
    monkeypatch: pytest.MonkeyPatch,
    pdf_content: bytes,
    edits: list[TextEdit],
    pages: list[int] | None,
    message: str,
) -> None:
    renderer = _Renderer(b"%PDF")
    _patch_rendering(monkeypatch, _edited_run(pdf_content), renderer, RenderedPdf(b"%PDF", 2))

    with pytest.raises(ValueError, match=message):
        _sdk().render_pdf(pdf_content, "key", edits, pages=pages)

    assert renderer.translations == []


@pytest.mark.parametrize(
    ("error", "error_type"),
    [
        (RuntimeError("secret"), "RuntimeError"),
        (
            Text2PdfError(
                "refused",
                phase="plan page",
                error_type="AuthenticationError",
                page=1,
                model=None,
                stack=(),
            ),
            "AuthenticationError",
        ),
    ],
)
def test_render_pdf_reports_a_failed_rendering(
    monkeypatch: pytest.MonkeyPatch,
    pdf_content: bytes,
    error: Exception,
    error_type: str,
) -> None:
    _patch_rendering(monkeypatch, _edited_run(pdf_content), _Renderer(b"%PDF", error))
    events: list[RunEvent] = []

    with pytest.raises(RuntimeError):
        _sdk().render_pdf(pdf_content, "key", on_event=events.append)

    assert (events[-1].kind, events[-1].error_type) == (
        RunEventKind.STEP_FAILED,
        error_type,
    )
