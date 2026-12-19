"""Context-local scope that keeps the cache entries of several owners apart."""

import hashlib
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token

_active_scope: ContextVar[str | None] = ContextVar(
    "translate_pdf_cache_scope", default=None
)


@contextmanager
def use_cache_scope(scope: str | None) -> Iterator[None]:
    """Store and find cache entries under a scope until the context exits."""
    token: Token[str | None] = _active_scope.set(scope)
    try:
        yield
    finally:
        _active_scope.reset(token)


def current_cache_scope() -> str | None:
    """Return the active scope, if any."""
    return _active_scope.get()


def scope_digest(digest: bytes) -> bytes:
    """Return a SHA-256 digest as the active scope stores it.

    Without a scope it stays as it is, so existing entries keep their keys.
    """
    scope = _active_scope.get()
    if scope is None:
        return digest
    # The digest has a fixed length, so no two pairs give the same input.
    return hashlib.sha256(digest + scope.encode("utf-8")).digest()
