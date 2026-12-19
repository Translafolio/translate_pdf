import hashlib

import pytest

from translate_pdf.shared.database.utils.cache_scope import (
    scope_digest,
    use_cache_scope,
)

DIGEST = hashlib.sha256(b"document").digest()


def test_digest_is_unchanged_without_a_scope() -> None:
    assert scope_digest(DIGEST) == DIGEST
    with use_cache_scope(None):
        assert scope_digest(DIGEST) == DIGEST


def test_scoped_digest_is_a_distinct_stable_sha256_per_scope() -> None:
    with use_cache_scope("user-1"):
        first = scope_digest(DIGEST)
        assert scope_digest(DIGEST) == first
    with use_cache_scope("user-2"):
        second = scope_digest(DIGEST)

    assert len(first) == 32
    assert len(second) == 32
    assert len({DIGEST, first, second}) == 3
    assert first == hashlib.sha256(DIGEST + b"user-1").digest()


def test_previous_scope_is_restored_on_exit() -> None:
    with use_cache_scope("outer"):
        outer = scope_digest(DIGEST)
        with use_cache_scope("inner"):
            assert scope_digest(DIGEST) != outer
        assert scope_digest(DIGEST) == outer
        with use_cache_scope(None):
            assert scope_digest(DIGEST) == DIGEST
        assert scope_digest(DIGEST) == outer

    assert scope_digest(DIGEST) == DIGEST


def test_scope_is_restored_after_an_exception() -> None:
    with use_cache_scope("outer"):
        outer = scope_digest(DIGEST)
        with pytest.raises(RuntimeError, match="boom"), use_cache_scope("inner"):
            raise RuntimeError("boom")
        assert scope_digest(DIGEST) == outer

    with pytest.raises(RuntimeError, match="boom"), use_cache_scope("only"):
        raise RuntimeError("boom")
    assert scope_digest(DIGEST) == DIGEST
