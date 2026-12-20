"""Deletion of cached results, by scope or by age."""

from datetime import timedelta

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


def delete_unused_results(unused_for: timedelta) -> int:
    """Delete documents and layouts of every scope that were not used for this long.

    Returns how many documents were deleted. Their pages, translations, runs and PDFs
    are deleted with them.
    """
    with open_connection() as connection, connection.cursor() as cursor:
        cursor.execute(
            "DELETE FROM documents WHERE updated_at < CURRENT_TIMESTAMP - %s",
            (unused_for,),
        )
        deleted_documents = cursor.rowcount
        cursor.execute(
            """
            DELETE FROM text2pdf_layout_cache
            WHERE updated_at < CURRENT_TIMESTAMP - %s
            """,
            (unused_for,),
        )
        return deleted_documents
