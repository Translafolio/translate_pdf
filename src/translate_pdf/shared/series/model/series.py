from dataclasses import dataclass


@dataclass(frozen=True)
class Series:
    """A work spanning several documents, with alternative titles in any script."""

    id: int
    title: str
    aliases: tuple[str, ...] = ()

    @property
    def names(self) -> tuple[str, ...]:
        """Return the title followed by every alias."""
        return (self.title, *self.aliases)
