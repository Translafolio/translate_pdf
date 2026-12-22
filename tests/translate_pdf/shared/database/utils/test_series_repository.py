from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from decimal import Decimal
from typing import Self

import pytest

from translate_pdf.shared.database.utils import series_repository as repository
from translate_pdf.shared.database.utils.cache_scope import (
    scope_digest,
    use_cache_scope,
)
from translate_pdf.shared.series.model.series import Series
from translate_pdf.shared.series.model.series_entry import SeriesEntry
from translate_pdf.shared.series.model.series_match import SeriesMatch
from translate_pdf.shared.series.model.series_match_source import SeriesMatchSource


class Cursor:
    def __init__(
        self,
        ones: Sequence[tuple[object, ...] | None] = (),
        many: Sequence[tuple[object, ...]] = (),
        rowcount: int = 1,
    ) -> None:
        self.ones = list(ones)
        self.many = many
        self.rowcount = rowcount
        self.calls: list[tuple[str, object]] = []

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> bool:
        return False

    def execute(self, query: str, params: object = None) -> None:
        self.calls.append((query, params))

    def fetchone(self) -> tuple[object, ...] | None:
        return self.ones.pop(0)

    def fetchall(self) -> Sequence[tuple[object, ...]]:
        return self.many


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


def _patch_connection(monkeypatch: pytest.MonkeyPatch, cursor: Cursor) -> None:
    monkeypatch.setattr(repository, "open_connection", lambda: _connection(cursor))


def test_list_series_reads_titles_and_aliases(monkeypatch: pytest.MonkeyPatch) -> None:
    cursor = Cursor(many=[(1, "One Piece", ["ワンピース"]), (2, "Kaiju No. 8", [])])
    _patch_connection(monkeypatch, cursor)

    assert repository.list_series() == [
        Series(1, "One Piece", ("ワンピース",)),
        Series(2, "Kaiju No. 8"),
    ]
    assert Series(1, "One Piece", ("ワンピース",)).names == ("One Piece", "ワンピース")


@pytest.mark.parametrize("search", [None, "piece"])
def test_list_series_entries(monkeypatch: pytest.MonkeyPatch, search: str | None) -> None:
    cursor = Cursor(many=[("One Piece", ["ワンピース"], 3), ("Kaiju No. 8", [], 0)])
    _patch_connection(monkeypatch, cursor)

    assert repository.list_series_entries(search, 20, 40) == [
        SeriesEntry("One Piece", ("ワンピース",), 3),
        SeriesEntry("Kaiju No. 8", (), 0),
    ]
    assert cursor.calls[0][1] == {"search": search or "", "limit": 20, "offset": 40}


def test_save_series_cleans_names_and_skips_duplicate_aliases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cursor = Cursor(ones=[(7,), (7, "One Piece", ["ワンピース"])])
    _patch_connection(monkeypatch, cursor)

    series = repository.save_series(
        "  One   Piece ", ["ワンピース", "One Piece", " ワンピース "]
    )

    assert series == Series(7, "One Piece", ("ワンピース",))
    assert cursor.calls[0][1] == ("One Piece",)
    alias_calls = [params for query, params in cursor.calls if "series_aliases (" in query]
    assert alias_calls == [(7, "ワンピース")]


def test_save_series_rejects_bad_names_and_missing_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="title must not be blank"):
        repository.save_series("  ")
    with pytest.raises(ValueError, match="alias must be at most"):
        repository.save_series("One Piece", ["x" * 256])

    _patch_connection(monkeypatch, Cursor(ones=[None]))
    with pytest.raises(RuntimeError, match="did not return"):
        repository.save_series("One Piece")

    _patch_connection(monkeypatch, Cursor(ones=[(7,), None]))
    with pytest.raises(RuntimeError, match="not registered: 7"):
        repository.save_series("One Piece")


def test_get_reusable_document_series(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_connection(monkeypatch, Cursor(ones=[None]))
    assert repository.get_reusable_document_series(b"sha") is None

    cursor = Cursor(ones=[(3,), (3, "One Piece", [])])
    _patch_connection(monkeypatch, cursor)
    match = repository.get_reusable_document_series(b"sha")

    assert match == SeriesMatch(Series(3, "One Piece"), SeriesMatchSource.DOCUMENT, 1.0)
    assert cursor.calls[0][1] == (b"sha", ["EXPLICIT", "DOCUMENT", "PAGE"])


def test_get_reusable_document_series_looks_up_the_scoped_digest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cursor = Cursor(ones=[None])
    _patch_connection(monkeypatch, cursor)

    with use_cache_scope("user-1"):
        repository.get_reusable_document_series(b"sha")
        scoped = scope_digest(b"sha")

    assert scoped != b"sha"
    assert cursor.calls[0][1] == (scoped, ["EXPLICIT", "DOCUMENT", "PAGE"])


def test_assign_document_series(monkeypatch: pytest.MonkeyPatch) -> None:
    match = SeriesMatch(Series(3, "One Piece"), SeriesMatchSource.FILENAME, 0.93333)
    cursor = Cursor()
    _patch_connection(monkeypatch, cursor)

    repository.assign_document_series(11, match)

    assert cursor.calls[0][1] == (3, "FILENAME", Decimal("0.9333"), 11)

    _patch_connection(monkeypatch, Cursor(rowcount=0))
    with pytest.raises(RuntimeError, match="Document is not registered: 11"):
        repository.assign_document_series(11, match)


@pytest.mark.parametrize(
    ("row", "message"),
    [
        (("1", "One Piece", []), "series has an invalid type"),
        ((1, None, []), "series has an invalid type"),
        ((1, "One Piece", "alias"), "aliases have an invalid type"),
        ((1, "One Piece", [1]), "aliases have an invalid type"),
    ],
)
def test_series_rows_are_type_checked(row: tuple[object, ...], message: str) -> None:
    with pytest.raises(TypeError, match=message):
        repository._series_from_row(row)
