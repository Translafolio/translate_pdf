import hashlib
import json
from typing import cast

from psycopg2.errors import UndefinedTable
from psycopg2.extensions import cursor as PgCursor

from ...config.database import open_connection
from ...pdf.model.constant import MAX_OUTPUT_PDF_SIZE_BYTES, MAX_OUTPUT_PDF_SIZE_MIB
from ...pdf.model.pdf_output_size_error import PdfOutputSizeError
from ..model.cached_pdf import CachedPdf
from ..model.cached_pdf_origin import CachedPdfOrigin
from ..model.constant import CACHE_USE_INTERVAL
from .cache_scope import current_cache_scope, scope_digest


def get_cached_pdf(cache_key: str) -> CachedPdf | None:
    """Return a stored PDF, or None when the active scope has none under the key."""
    with open_connection() as connection, connection.cursor() as cursor:
        _record_pdf_use(cursor, cache_key)
        cursor.execute(
            """
            SELECT c.pdf_content, c.pdf_sha256, c.page_count
            FROM text2pdf_cache AS c
            JOIN processing_runs AS r ON r.id = c.run_id
            JOIN documents AS d ON d.id = r.document_id
            WHERE c.cache_key = %(cache_key)s
              AND (%(scope)s::text IS NULL OR d.cache_scope = %(scope)s)
            """,
            _cached_pdf_parameters(cache_key),
        )
        row = cursor.fetchone()
        if row is None:
            return None
        return CachedPdf(
            content=bytes(row[0]), sha256=bytes(row[1]), page_count=int(row[2])
        )


def get_cached_pdf_origin(cache_key: str) -> CachedPdfOrigin | None:
    """Return what a stored PDF of the active scope was rendered from, or None."""
    with open_connection() as connection, connection.cursor() as cursor:
        _record_pdf_use(cursor, cache_key)
        cursor.execute(
            """
            SELECT c.run_id, c.settings ->> 'source'
            FROM text2pdf_cache AS c
            JOIN processing_runs AS r ON r.id = c.run_id
            JOIN documents AS d ON d.id = r.document_id
            WHERE c.cache_key = %(cache_key)s
              AND (%(scope)s::text IS NULL OR d.cache_scope = %(scope)s)
            """,
            _cached_pdf_parameters(cache_key),
        )
        row = cursor.fetchone()
    if row is None:
        return None
    return CachedPdfOrigin(run_id=int(row[0]), source_sha256=str(row[1]))


def _record_pdf_use(cursor: PgCursor, cache_key: str) -> None:
    """Record the use of a stored PDF, at most once a day.

    Doing it first keeps the PDF from being deleted as unused while it is read.
    """
    cursor.execute(
        """
        UPDATE documents SET updated_at = CURRENT_TIMESTAMP
        WHERE id = (
            SELECT d.id
            FROM text2pdf_cache AS c
            JOIN processing_runs AS r ON r.id = c.run_id
            JOIN documents AS d ON d.id = r.document_id
            WHERE c.cache_key = %(cache_key)s
              AND (%(scope)s::text IS NULL OR d.cache_scope = %(scope)s)
        )
          AND updated_at < CURRENT_TIMESTAMP - %(interval)s
        """,
        {**_cached_pdf_parameters(cache_key), "interval": CACHE_USE_INTERVAL},
    )


def _cached_pdf_parameters(cache_key: str) -> dict[str, object]:
    """Without a scope, the caller is trusted with the PDFs of every scope."""
    return {"cache_key": bytes.fromhex(cache_key), "scope": current_cache_scope()}


def save_cached_pdf(
    cache_key: str,
    run_id: int,
    settings: dict[str, object],
    content: bytes,
    page_count: int,
) -> None:
    """Store a generated PDF.

    Raises:
        PdfOutputSizeError: If the PDF is larger than the database can take.
    """
    if len(content) > MAX_OUTPUT_PDF_SIZE_BYTES:
        raise PdfOutputSizeError(
            f"Translated PDF has {len(content) / 1024**2:.0f} MiB and exceeds the "
            f"{MAX_OUTPUT_PDF_SIZE_MIB} MiB size limit"
        )
    with open_connection() as connection, connection.cursor() as cursor:
        cursor.execute(
            """
            INSERT INTO text2pdf_cache (
                cache_key, run_id, settings, pdf_content, pdf_sha256, page_count
            ) VALUES (%s, %s, %s::jsonb, %s, %s, %s)
            ON CONFLICT (cache_key) DO UPDATE SET
                run_id = EXCLUDED.run_id,
                settings = EXCLUDED.settings,
                pdf_content = EXCLUDED.pdf_content,
                pdf_sha256 = EXCLUDED.pdf_sha256,
                page_count = EXCLUDED.page_count,
                updated_at = CURRENT_TIMESTAMP
            """,
            (
                bytes.fromhex(cache_key),
                run_id,
                json.dumps(settings),
                content,
                hashlib.sha256(content).digest(),
                page_count,
            ),
        )


def get_cached_text2pdf_layout(cache_key: bytes) -> dict[str, object] | None:
    scoped_key = scope_digest(cache_key)
    try:
        with open_connection() as connection, connection.cursor() as cursor:
            # Record the use, at most once a day.
            cursor.execute(
                """
                UPDATE text2pdf_layout_cache SET updated_at = CURRENT_TIMESTAMP
                WHERE cache_key = %s AND updated_at < CURRENT_TIMESTAMP - %s
                """,
                (scoped_key, CACHE_USE_INTERVAL),
            )
            cursor.execute(
                "SELECT response FROM text2pdf_layout_cache WHERE cache_key = %s",
                (scoped_key,),
            )
            row = cursor.fetchone()
    except UndefinedTable as error:
        raise RuntimeError(
            "Text-to-PDF layout cache schema is missing; run database/01_schema.sql."
        ) from error
    if row is None:
        return None
    response: object = row[0]
    if not isinstance(response, dict) or not all(
        isinstance(key, str) for key in response
    ):
        return None
    return cast(dict[str, object], response)


def save_cached_text2pdf_layout(
    cache_key: bytes, response: dict[str, object]
) -> dict[str, object]:
    scoped_key = scope_digest(cache_key)
    try:
        with open_connection() as connection, connection.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO text2pdf_layout_cache (cache_key, response, cache_scope)
                VALUES (%s, %s::jsonb, %s)
                ON CONFLICT (cache_key) DO NOTHING
                """,
                (
                    scoped_key,
                    json.dumps(response, ensure_ascii=False),
                    current_cache_scope(),
                ),
            )
            cursor.execute(
                "SELECT response FROM text2pdf_layout_cache WHERE cache_key = %s",
                (scoped_key,),
            )
            row = cursor.fetchone()
    except UndefinedTable as error:
        raise RuntimeError(
            "Text-to-PDF layout cache schema is missing; run database/01_schema.sql."
        ) from error
    if row is None:
        raise RuntimeError("Persisted text-to-PDF layout cache entry was not found")
    stored_response: object = row[0]
    if not isinstance(stored_response, dict) or not all(
        isinstance(key, str) for key in stored_response
    ):
        raise TypeError("Persisted text-to-PDF layout cache entry is invalid")
    return cast(dict[str, object], stored_response)


def save_text2pdf_page_plan(
    run_id: int, page_number: int, plan: dict[str, object]
) -> None:
    with open_connection() as connection, connection.cursor() as cursor:
        cursor.execute(
            """
            INSERT INTO text2pdf_page_plans (run_id, page_number, plan)
            VALUES (%s, %s, %s::jsonb)
            ON CONFLICT (run_id, page_number) DO UPDATE SET
                plan = EXCLUDED.plan,
                updated_at = CURRENT_TIMESTAMP
            """,
            (run_id, page_number, json.dumps(plan, ensure_ascii=False)),
        )
