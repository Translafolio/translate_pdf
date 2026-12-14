"""Glossary terms of a series and their translations per target language."""

from collections.abc import Mapping

from ...config.database import open_connection
from ...glossary.model.constant import GLOSSARY_TERM_MAX_LENGTH
from ...glossary.model.glossary_term import GlossaryTerm
from ...glossary.model.glossary_term_kind import GlossaryTermKind
from ...language.utils.language_tag import normalize_source_language


def load_glossary_terms(
    series_id: int,
    source_language: str,
    target_language: str,
) -> tuple[GlossaryTerm, ...]:
    """Return the series terms in ``source_language`` translated to the target.

    Terms without a translation for the target language are left out.
    """
    with open_connection() as connection, connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT t.source_term, gt.translation, t.term_kind::text
            FROM glossary_terms AS t
            JOIN glossary_translations AS gt ON gt.term_id = t.id
            JOIN languages AS l ON l.id = gt.language_id
            WHERE t.series_id = %s
              AND t.source_language = %s
              AND l.language_tag = %s
            ORDER BY t.source_term
            """,
            (
                series_id,
                normalize_source_language(source_language),
                target_language.strip(),
            ),
        )
        return tuple(
            GlossaryTerm(
                source_term=str(row[0]),
                translation=str(row[1]),
                kind=GlossaryTermKind(str(row[2])),
            )
            for row in cursor.fetchall()
        )


def load_glossary_source_terms(series_id: int, source_language: str) -> tuple[str, ...]:
    """Return the series terms in ``source_language``, whatever their translations.

    Terms are ordered by kind, characters and places first, then alphabetically,
    so a capped list keeps the names most likely to appear.
    """
    with open_connection() as connection, connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT source_term
            FROM glossary_terms
            WHERE series_id = %s
              AND source_language = %s
            ORDER BY term_kind, source_term
            """,
            (series_id, normalize_source_language(source_language)),
        )
        return tuple(str(row[0]) for row in cursor.fetchall())


def save_glossary_term(
    series_id: int,
    source_language: str,
    source_term: str,
    translations: Mapping[str, str],
    kind: GlossaryTermKind = GlossaryTermKind.OTHER,
) -> None:
    """Create or update a term and set its translation for each target language.

    Raises:
        ValueError: If a value is blank or too long, or a target language is
            not registered.
    """
    term = _clean_value(source_term, "source term")
    clean_translations = {
        language.strip(): _clean_value(translation, "translation")
        for language, translation in translations.items()
    }
    with open_connection() as connection, connection.cursor() as cursor:
        cursor.execute(
            """
            INSERT INTO glossary_terms (series_id, source_language, source_term, term_kind)
            VALUES (%s, %s, %s, %s::glossary_term_kind)
            ON CONFLICT (series_id, source_language, source_term) DO UPDATE SET
                term_kind = EXCLUDED.term_kind
            RETURNING id
            """,
            (series_id, normalize_source_language(source_language), term, kind.value),
        )
        row = cursor.fetchone()
        if row is None:
            raise RuntimeError("Database did not return the stored glossary term")
        term_id = int(row[0])
        for language_tag, translation in clean_translations.items():
            cursor.execute(
                """
                INSERT INTO glossary_translations (term_id, language_id, translation)
                SELECT %s, id, %s
                FROM languages
                WHERE language_tag = %s
                ON CONFLICT (term_id, language_id) DO UPDATE SET
                    translation = EXCLUDED.translation
                """,
                (term_id, translation, language_tag),
            )
            if cursor.rowcount != 1:
                raise ValueError(f"Target language is not registered: {language_tag}")


def _clean_value(value: str, label: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"Glossary {label} must not be blank")
    if len(cleaned) > GLOSSARY_TERM_MAX_LENGTH:
        raise ValueError(
            f"Glossary {label} must be at most {GLOSSARY_TERM_MAX_LENGTH} characters"
        )
    return cleaned
