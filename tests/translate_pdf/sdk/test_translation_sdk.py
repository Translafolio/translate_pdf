from collections.abc import Callable
from dataclasses import replace
from datetime import timedelta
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
from translate_pdf.sdk.v1.model.sdk_config import SdkConfig
from translate_pdf.sdk.v1.utils import translation_sdk as sdk_module
from translate_pdf.sdk.v1.utils.translation_sdk import TranslationSDK
from translate_pdf.shared.config.database import DatabaseConfig
from translate_pdf.shared.database.model.constant import CACHE_USE_INTERVAL
from translate_pdf.shared.database.utils.cache_scope import scope_digest
from translate_pdf.shared.database.utils.connection_scope import (
    current_connection_provider,
)
from translate_pdf.shared.glossary.model.glossary_term import GlossaryTerm
from translate_pdf.shared.glossary.model.glossary_term_kind import GlossaryTermKind
from translate_pdf.shared.language.model.language import Language
from translate_pdf.shared.litellm.utils.token_usage import empty_token_usage
from translate_pdf.shared.pdf.model.pdf_validation_error import PdfValidationError
from translate_pdf.shared.progress.model.run_event import (
    RunEvent,
    RunEventKind,
    RunStep,
)
from translate_pdf.shared.series.model.series import Series
from translate_pdf.shared.series.model.series_match import SeriesMatch
from translate_pdf.shared.series.model.series_match_source import SeriesMatchSource
from translate_pdf.text2pdf.model.rendered_pdf import RenderedPdf
from translate_pdf.text2pdf.model.text2pdf_config import Text2PdfConfig
from translate_pdf.translate.model.metadata import TranslationMetadata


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
