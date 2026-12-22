"""Series, their alternative titles, and the series assigned to each document."""

from collections.abc import Sequence
from decimal import Decimal

from psycopg2.extensions import cursor as PgCursor

from ...config.database import open_connection
from ...series.model.constant import SERIES_TITLE_MAX_LENGTH
from ...series.model.series import Series
from ...series.model.series_entry import SeriesEntry
from ...series.model.series_match import SeriesMatch
from ...series.model.series_match_source import SeriesMatchSource
from .cache_scope import scope_digest

# Assignments reused for later runs of the same file: explicit ones, and a title
# logo read from the file itself. Metadata and file name guesses are redone.
_REUSABLE_SOURCES = (
    SeriesMatchSource.EXPLICIT.value,
    SeriesMatchSource.DOCUMENT.value,
    SeriesMatchSource.PAGE.value,
)


def list_series() -> list[Series]:
    """Return every series with its aliases, ordered by title."""
    with open_connection() as connection, connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT s.id, s.title,
                   COALESCE(
                       array_agg(a.alias ORDER BY a.alias)
                           FILTER (WHERE a.alias IS NOT NULL),
                       '{}'
                   )
            FROM series AS s
            LEFT JOIN series_aliases AS a ON a.series_id = s.id
            GROUP BY s.id, s.title
            ORDER BY s.title
            """
        )
        return [_series_from_row(row) for row in cursor.fetchall()]


def list_series_entries(search: str | None, limit: int, offset: int) -> list[SeriesEntry]:
    """Return a page of the series, by title, that have ``search`` in any title."""
    with open_connection() as connection, connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT s.title,
                   ARRAY(
                       SELECT a.alias
                       FROM series_aliases AS a
                       WHERE a.series_id = s.id
                       ORDER BY a.alias
                   ),
                   (SELECT count(*) FROM glossary_terms AS t WHERE t.series_id = s.id)
            FROM series AS s
            WHERE position(lower(%(search)s) IN lower(s.title)) > 0
               OR EXISTS (
                   SELECT 1
                   FROM series_aliases AS a
                   WHERE a.series_id = s.id
                     AND position(lower(%(search)s) IN lower(a.alias)) > 0
               )
            ORDER BY s.title
            LIMIT %(limit)s OFFSET %(offset)s
            """,
            # Every text contains the empty one.
            {"search": search or "", "limit": limit, "offset": offset},
        )
        return [
            SeriesEntry(
                title=str(title),
                aliases=tuple(str(alias) for alias in aliases),
                term_count=int(term_count),
            )
            for title, aliases, term_count in cursor.fetchall()
        ]


def save_series(title: str, aliases: Sequence[str] = ()) -> Series:
    """Create a series or add aliases to an existing one, and return it."""
    clean_title = _clean_name(title, "title")
    clean_aliases = list(
        dict.fromkeys(
            alias
            for alias in (_clean_name(value, "alias") for value in aliases)
            if alias != clean_title
        )
    )
    with open_connection() as connection, connection.cursor() as cursor:
        cursor.execute(
            """
            INSERT INTO series (title)
            VALUES (%s)
            ON CONFLICT (title) DO UPDATE SET title = EXCLUDED.title
            RETURNING id
            """,
            (clean_title,),
        )
        row = cursor.fetchone()
        if row is None:
            raise RuntimeError("Database did not return the stored series")
        series_id = int(row[0])
        for alias in clean_aliases:
            cursor.execute(
                """
                INSERT INTO series_aliases (series_id, alias)
                VALUES (%s, %s)
                ON CONFLICT (series_id, alias) DO NOTHING
                """,
                (series_id, alias),
            )
        return _load_series(cursor, series_id)


def get_reusable_document_series(file_sha256: bytes) -> SeriesMatch | None:
    """Return the series assigned earlier to the same file on firm grounds, if any."""
    with open_connection() as connection, connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT series_id
            FROM documents
            WHERE file_sha256 = %s
              AND series_id IS NOT NULL
              AND series_source::text = ANY(%s)
            """,
            (scope_digest(file_sha256), list(_REUSABLE_SOURCES)),
        )
        row = cursor.fetchone()
        if row is None:
            return None
        series = _load_series(cursor, int(row[0]))
        return SeriesMatch(series, SeriesMatchSource.DOCUMENT, 1.0)


def assign_document_series(document_id: int, match: SeriesMatch) -> None:
    """Record the series chosen for a document, with its source and score."""
    with open_connection() as connection, connection.cursor() as cursor:
        cursor.execute(
            """
            UPDATE documents
            SET series_id = %s,
                series_source = %s::series_match_source,
                series_score = %s
            WHERE id = %s
            """,
            (
                match.series.id,
                match.source.value,
                Decimal(f"{match.score:.4f}"),
                document_id,
            ),
        )
        if cursor.rowcount != 1:
            raise RuntimeError(f"Document is not registered: {document_id}")


def _load_series(cursor: PgCursor, series_id: int) -> Series:
    cursor.execute(
        """
        SELECT s.id, s.title,
               COALESCE(
                   array_agg(a.alias ORDER BY a.alias)
                       FILTER (WHERE a.alias IS NOT NULL),
                   '{}'
               )
        FROM series AS s
        LEFT JOIN series_aliases AS a ON a.series_id = s.id
        WHERE s.id = %s
        GROUP BY s.id, s.title
        """,
        (series_id,),
    )
    row = cursor.fetchone()
    if row is None:
        raise RuntimeError(f"Series is not registered: {series_id}")
    return _series_from_row(row)


def _series_from_row(row: tuple[object, ...]) -> Series:
    series_id, title, aliases = row
    if not isinstance(series_id, int) or not isinstance(title, str):
        raise TypeError("Stored series has an invalid type")
    if not isinstance(aliases, list) or not all(isinstance(alias, str) for alias in aliases):
        raise TypeError("Stored series aliases have an invalid type")
    return Series(id=series_id, title=title, aliases=tuple(str(alias) for alias in aliases))


def _clean_name(value: str, label: str) -> str:
    cleaned = " ".join(value.split())
    if not cleaned:
        raise ValueError(f"Series {label} must not be blank")
    if len(cleaned) > SERIES_TITLE_MAX_LENGTH:
        raise ValueError(
            f"Series {label} must be at most {SERIES_TITLE_MAX_LENGTH} characters"
        )
    return cleaned
