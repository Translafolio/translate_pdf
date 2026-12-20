from collections.abc import Iterator
from contextlib import contextmanager
from datetime import timedelta
from typing import Self

import pytest

from translate_pdf.shared.database.utils import cache_repository as repository


class Cursor:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[object, ...]]] = []
        self.rowcount = 0

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> bool:
        return False

    def execute(self, query: str, params: tuple[object, ...]) -> None:
        self.calls.append((query, params))


class Connection:
    def __init__(self, cursor: Cursor) -> None:
        self._cursor = cursor

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> bool:
        return False

    def cursor(self) -> Cursor:
        return self._cursor


def test_delete_cached_results_removes_documents_and_layouts_of_the_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cursor = Cursor()
    opened: list[Connection] = []

    @contextmanager
    def connection() -> Iterator[Connection]:
        opened.append(Connection(cursor))
        yield opened[-1]

    monkeypatch.setattr(repository, "open_connection", connection)

    repository.delete_cached_results("user-1")

    # Both deletes share one connection, and so one transaction.
    assert len(opened) == 1
    assert cursor.calls == [
        ("DELETE FROM documents WHERE cache_scope = %s", ("user-1",)),
        ("DELETE FROM text2pdf_layout_cache WHERE cache_scope = %s", ("user-1",)),
    ]


def test_delete_unused_results_deletes_old_documents_and_layouts_and_counts_documents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cursor = Cursor()
    cursor.rowcount = 3
    opened: list[Connection] = []

    @contextmanager
    def connection() -> Iterator[Connection]:
        opened.append(Connection(cursor))
        yield opened[-1]

    monkeypatch.setattr(repository, "open_connection", connection)
    unused_for = timedelta(days=90)

    assert repository.delete_unused_results(unused_for) == 3

    # Both deletes share one connection, and so one transaction.
    assert len(opened) == 1
    documents, layouts = cursor.calls
    assert "DELETE FROM documents" in documents[0]
    assert "updated_at < CURRENT_TIMESTAMP - %s" in documents[0]
    assert documents[1] == (unused_for,)
    assert "DELETE FROM text2pdf_layout_cache" in layouts[0]
    assert "updated_at < CURRENT_TIMESTAMP - %s" in layouts[0]
    assert layouts[1] == (unused_for,)
