from dataclasses import dataclass


@dataclass(frozen=True)
class CachedPdfOrigin:
    """The run that rendered a stored PDF and the SHA-256 of the PDF its steps read."""

    run_id: int
    source_sha256: str
