from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Self
from unittest.mock import MagicMock

import pytest
from psycopg2.errors import UndefinedTable

from translate_pdf.shared.database.model.cached_pdf_origin import CachedPdfOrigin
from translate_pdf.shared.database.model.constant import CACHE_USE_INTERVAL
from translate_pdf.shared.database.utils import text2pdf_repository as repository
from translate_pdf.shared.database.utils.cache_scope import (
    scope_digest,
    use_cache_scope,
)
from translate_pdf.shared.pdf.model.pdf_output_size_error import PdfOutputSizeError


class Cursor:
    def __init__(self, rows: Sequence[tuple[object, ...] | None]) -> None:
        self.rows = iter(rows)
        self.calls: list[tuple[str, tuple[object, ...] | dict[str, object] | None]] = []
        self.execute_error: UndefinedTable | None = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> bool:
        return False

    def execute(self, query: str, params: tuple[object, ...] | dict[str, object] | None = None) -> None:
        self.calls.append((query, params))
        if self.execute_error is not None:
            raise self.execute_error

    def fetchone(self) -> tuple[object, ...] | None:
        return next(self.rows, None)


class Connection:
    def __init__(self, cursor: Cursor) -> None:
        self._cursor = cursor

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> bool:
        return False

    def cursor(self) -> Cursor:
        return self._cursor


@contextmanager
def _connection(cursor: Cursor) -> Iterator[Connection]:
    yield Connection(cursor)


def _patch_connection(
    monkeypatch: pytest.MonkeyPatch, rows: Sequence[tuple[object, ...] | None]
) -> Cursor:
    cursor = Cursor(rows)
    monkeypatch.setattr(repository, "open_connection", lambda: _connection(cursor))
    return cursor


def test_get_cached_pdf_records_the_use_before_reading_the_pdf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cursor = _patch_connection(monkeypatch, [(b"pdf", b"hash", 2), None])

    cached = repository.get_cached_pdf("00ff")
    missing = repository.get_cached_pdf("00ff")

    assert cached is not None
    assert (cached.content, cached.sha256, cached.page_count) == (b"pdf", b"hash", 2)
    assert missing is None
    touch, select = cursor.calls[:2]
    assert touch[0].lstrip().startswith("UPDATE documents SET updated_at")
    assert touch[1] == {
        "cache_key": b"\x00\xff",
        "scope": None,
        "interval": CACHE_USE_INTERVAL,
    }
    assert "SELECT c.pdf_content" in select[0]
    assert select[1] == {"cache_key": b"\x00\xff", "scope": None}


def test_get_cached_layout_returns_dict_and_handles_missing_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cursor = _patch_connection(monkeypatch, [({"placements": []},)])

    assert repository.get_cached_text2pdf_layout(b"key") == {"placements": []}
    assert repository.get_cached_text2pdf_layout(b"missing") is None
    assert cursor.calls[1][1] == (b"key",)


@pytest.mark.parametrize("value", [None, [], {1: "bad"}])
def test_get_cached_layout_rejects_non_string_key_payloads(
    monkeypatch: pytest.MonkeyPatch, value: object
) -> None:
    _patch_connection(monkeypatch, [(value,)])

    assert repository.get_cached_text2pdf_layout(b"key") is None


def test_layout_cache_schema_errors_are_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cursor = Cursor([])

    cursor.execute_error = UndefinedTable("missing table")
    monkeypatch.setattr(repository, "open_connection", lambda: _connection(cursor))

    with pytest.raises(RuntimeError, match="layout cache schema is missing"):
        repository.get_cached_text2pdf_layout(b"key")
    with pytest.raises(RuntimeError, match="layout cache schema is missing"):
        repository.save_cached_text2pdf_layout(b"key", {"placements": []})


def test_save_cached_layout_reads_back_the_persisted_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cursor = _patch_connection(
        monkeypatch, [({"placements": [{"spanIds": [0]}]},)]
    )

    stored = repository.save_cached_text2pdf_layout(
        b"key", {"placements": [{"spanIds": [0]}]}
    )

    assert stored == {"placements": [{"spanIds": [0]}]}
    assert len(cursor.calls) == 2


def test_save_cached_layout_rejects_missing_or_invalid_readback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_connection(monkeypatch, [None])
    with pytest.raises(RuntimeError, match="was not found"):
        repository.save_cached_text2pdf_layout(b"key", {"placements": []})

    _patch_connection(monkeypatch, [([],)])
    with pytest.raises(TypeError, match="entry is invalid"):
        repository.save_cached_text2pdf_layout(b"key", {"placements": []})


def test_save_cached_pdf_and_page_plan_issue_upserts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connection = MagicMock()
    cursor = MagicMock()
    connection.__enter__.return_value = connection
    connection.cursor.return_value = cursor
    cursor.__enter__.return_value = cursor
    monkeypatch.setattr(repository, "open_connection", lambda: connection)

    repository.save_cached_pdf("00ff", 4, {"font": "Noto"}, b"pdf", 2)
    repository.save_text2pdf_page_plan(4, 1, {"mode": "visual"})

    assert cursor.execute.call_count == 2


def test_layout_cache_uses_the_scoped_key_for_every_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cursor = _patch_connection(
        monkeypatch, [({"placements": []},), ({"placements": []},)]
    )

    with use_cache_scope("user-1"):
        scoped = scope_digest(b"key")
        repository.get_cached_text2pdf_layout(b"key")
        repository.save_cached_text2pdf_layout(b"key", {"placements": []})

    assert scoped != b"key"
    touch, select, insert, read_back = cursor.calls
    assert touch[1] == (scoped, CACHE_USE_INTERVAL)
    assert select[1] == (scoped,)
    assert insert[1] is not None
    assert insert[1][0] == scoped
    assert read_back[1] == (scoped,)


def test_layout_cache_uses_the_original_key_without_a_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cursor = _patch_connection(
        monkeypatch, [({"placements": []},), ({"placements": []},)]
    )

    repository.get_cached_text2pdf_layout(b"key")
    repository.save_cached_text2pdf_layout(b"key", {"placements": []})

    touch, select, insert, read_back = cursor.calls
    assert touch[1] == (b"key", CACHE_USE_INTERVAL)
    assert select[1] == (b"key",)
    assert insert[1] is not None
    assert insert[1][0] == b"key"
    assert read_back[1] == (b"key",)


def test_get_cached_pdf_origin_returns_the_run_and_its_source_or_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cursor = _patch_connection(monkeypatch, [(7, "abcd"), None])

    with use_cache_scope("user-1"):
        assert repository.get_cached_pdf_origin("00ff") == CachedPdfOrigin(7, "abcd")
    assert repository.get_cached_pdf_origin("00ff") is None
    touch, select = cursor.calls[:2]
    assert touch[0].lstrip().startswith("UPDATE documents SET updated_at")
    assert select[1] == {"cache_key": b"\x00\xff", "scope": "user-1"}


def test_a_pdf_that_the_database_cannot_take_is_refused_before_connecting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cursor = _patch_connection(monkeypatch, [])
    monkeypatch.setattr(repository, "MAX_OUTPUT_PDF_SIZE_MIB", 1)
    monkeypatch.setattr(repository, "MAX_OUTPUT_PDF_SIZE_BYTES", 1024**2)

    repository.save_cached_pdf("00ff", 4, {}, bytes(1024**2), 2)
    assert len(cursor.calls) == 1
    with pytest.raises(PdfOutputSizeError, match="has 2 MiB and exceeds the 1 MiB"):
        repository.save_cached_pdf("00ff", 4, {}, bytes(2 * 1024**2), 2)
    assert len(cursor.calls) == 1
