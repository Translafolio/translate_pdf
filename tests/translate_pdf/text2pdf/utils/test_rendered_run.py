import pytest

from translate_pdf.text2pdf.model.run_page_selection import RunPageSelection
from translate_pdf.text2pdf.utils import rendered_run as module
from translate_pdf.text2pdf.utils.rendered_run import (
    load_rendered_run,
    load_rendered_translation,
)


def _stored(
    monkeypatch: pytest.MonkeyPatch,
    run_id: int | None,
    app_config: dict[str, object] | None = None,
) -> list[tuple[object, ...]]:
    reads: list[tuple[object, ...]] = []
    monkeypatch.setattr(module, "get_cached_pdf_run_id", lambda key: run_id)
    monkeypatch.setattr(
        module,
        "get_processing_run_app_config",
        lambda run: app_config if app_config is not None else {"document": {"pages": None}},
    )
    monkeypatch.setattr(
        module,
        "get_processing_run_step_result",
        lambda run, step: reads.append(("all", run, step)) or {"step": step},
    )
    monkeypatch.setattr(
        module,
        "get_processing_run_step_pages",
        lambda run, step, pages: reads.append(("pages", run, step, pages)) or {"pages": pages},
    )
    monkeypatch.setattr(module, "deserialize_ocr_metadata", lambda value, run: ("ocr", value, run))
    monkeypatch.setattr(module, "deserialize_translation_metadata", lambda value: ("translation", value))
    return reads


def test_nothing_stored_under_the_key(monkeypatch: pytest.MonkeyPatch) -> None:
    _stored(monkeypatch, None)

    assert load_rendered_run("ab") is None
    assert load_rendered_translation("ab") is None


def test_load_rendered_run_reads_both_steps_and_the_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    _stored(monkeypatch, 7, {"document": {"pages": [5, 2, 5]}})

    run = load_rendered_run("ab")

    assert run is not None
    assert run.run_id == 7
    assert run.pages == RunPageSelection((2, 5))
    assert run.ocr == ("ocr", {"step": "ocr2pdf"}, 7)
    assert run.translation == ("translation", {"step": "translation"})


def test_load_rendered_translation_of_every_page(monkeypatch: pytest.MonkeyPatch) -> None:
    reads = _stored(monkeypatch, 7)

    stored = load_rendered_translation("ab")

    assert stored == (RunPageSelection(None), ("translation", {"step": "translation"}))
    assert reads == [("all", 7, "translation")]


def test_load_rendered_translation_of_one_page(monkeypatch: pytest.MonkeyPatch) -> None:
    reads = _stored(monkeypatch, 7, {"document": {"pages": [4, 6]}})

    assert load_rendered_translation("ab", 6) == (
        RunPageSelection((4, 6)),
        ("translation", {"pages": [2]}),
    )
    assert load_rendered_translation("ab", 5) == (
        RunPageSelection((4, 6)),
        ("translation", {"pages": []}),
    )
    assert reads == [("pages", 7, "translation", [2]), ("pages", 7, "translation", [])]


@pytest.mark.parametrize(
    ("app_config", "message"),
    [
        ({}, "no document"),
        ({"document": "x"}, "no document"),
        ({"document": {"pages": "1"}}, "invalid page selection"),
        ({"document": {"pages": [1, True]}}, "invalid page selection"),
        ({"document": {"pages": [1.0]}}, "invalid page selection"),
    ],
)
def test_invalid_stored_settings(
    monkeypatch: pytest.MonkeyPatch, app_config: dict[str, object], message: str
) -> None:
    _stored(monkeypatch, 7, app_config)

    with pytest.raises(TypeError, match=message):
        load_rendered_translation("ab")
