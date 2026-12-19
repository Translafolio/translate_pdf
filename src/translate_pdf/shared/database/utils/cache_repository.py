"""Deletion of everything that was cached under a scope."""

from ...config.database import open_connection


def delete_cached_results(cache_scope: str) -> None:
    """Delete a scope's documents and layouts in one transaction.

    The pages, translations, runs and PDFs of a document are deleted with it.
    """
    with open_connection() as connection, connection.cursor() as cursor:
        cursor.execute("DELETE FROM documents WHERE cache_scope = %s", (cache_scope,))
        cursor.execute(
            "DELETE FROM text2pdf_layout_cache WHERE cache_scope = %s", (cache_scope,)
        )
