from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Self

import pytest

from translate_pdf.shared.database.utils import glossary_repository as repository
from translate_pdf.shared.glossary.model.glossary_entry import GlossaryEntry
from translate_pdf.shared.glossary.model.glossary_term import GlossaryTerm
from translate_pdf.shared.glossary.model.glossary_term_kind import GlossaryTermKind


class Cursor:
    def __init__(
        self,
        one: tuple[object, ...] | None = None,
        many: Sequence[tuple[object, ...]] = (),
        rowcounts: Sequence[int] = (),
    ) -> None:
        self.one = one
        self.many = many
        self.rowcounts = list(rowcounts)
        self.rowcount = 1
        self.calls: list[tuple[str, object]] = []

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> bool:
        return False

    def execute(self, query: str, params: object = None) -> None:
        self.calls.append((query, params))
        if "glossary_translations" in query and self.rowcounts:
            self.rowcount = self.rowcounts.pop(0)

    def fetchone(self) -> tuple[object, ...] | None:
        return self.one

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


def test_load_glossary_terms(monkeypatch: pytest.MonkeyPatch) -> None:
    cursor = Cursor(many=[("エルバフ", "Elbaf", "PLACE")])
    _patch_connection(monkeypatch, cursor)

    terms = repository.load_glossary_terms(1, " JPN ", " spa ")

    assert terms == (GlossaryTerm("エルバフ", "Elbaf", GlossaryTermKind.PLACE),)
    assert cursor.calls[0][1] == (1, "jpn", "spa")


def test_load_glossary_source_terms(monkeypatch: pytest.MonkeyPatch) -> None:
    cursor = Cursor(many=[("ルフィ",), ("エルバフ",)])
    _patch_connection(monkeypatch, cursor)

    assert repository.load_glossary_source_terms(1, "jpn") == ("ルフィ", "エルバフ")
    assert cursor.calls[0][1] == (1, "jpn")


@pytest.mark.parametrize("search", [None, "elbaf"])
def test_list_glossary_entries(monkeypatch: pytest.MonkeyPatch, search: str | None) -> None:
    cursor = Cursor(
        many=[
            ("es-mx", "Elbaf", "PLACE", {"jpn": "エルバフ"}),
            ("xx", "word", "OTHER", {}),
        ]
    )
    _patch_connection(monkeypatch, cursor)

    # Known tags get the spelling of Language, and others stay as stored.
    assert repository.list_glossary_entries(1, search, 20, 40) == [
        GlossaryEntry("es-MX", "Elbaf", GlossaryTermKind.PLACE, {"jpn": "エルバフ"}),
        GlossaryEntry("xx", "word", GlossaryTermKind.OTHER, {}),
    ]
    assert cursor.calls[0][1] == {
        "series_id": 1,
        "search": search or "",
        "limit": 20,
        "offset": 40,
    }


def test_save_glossary_term_stores_each_translation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cursor = Cursor(one=(5,))
    _patch_connection(monkeypatch, cursor)

    repository.save_glossary_term(
        1, "JPN", " エルバフ ", {" spa ": " Elbaf ", "eng": "Elbaph"}, GlossaryTermKind.PLACE
    )

    assert cursor.calls[0][1] == (1, "jpn", "エルバフ", "PLACE")
    assert [params for _, params in cursor.calls[1:]] == [
        (5, "Elbaf", "spa"),
        (5, "Elbaph", "eng"),
    ]


def test_save_glossary_term_rejects_bad_values(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="source term must not be blank"):
        repository.save_glossary_term(1, "jpn", " ", {})
    with pytest.raises(ValueError, match="translation must be at most"):
        repository.save_glossary_term(1, "jpn", "エルバフ", {"spa": "x" * 1000})

    _patch_connection(monkeypatch, Cursor(one=None))
    with pytest.raises(RuntimeError, match="did not return"):
        repository.save_glossary_term(1, "jpn", "エルバフ", {"spa": "Elbaf"})

    _patch_connection(monkeypatch, Cursor(one=(5,), rowcounts=[0]))
    with pytest.raises(ValueError, match="not registered: xxx"):
        repository.save_glossary_term(1, "jpn", "エルバフ", {"xxx": "Elbaf"})
