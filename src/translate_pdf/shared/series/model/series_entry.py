from dataclasses import dataclass


@dataclass(frozen=True)
class SeriesEntry:
    """A registered series as listed to users.

    Attributes:
        title: The title it was registered with.
        aliases: Alternative titles, in alphabetical order.
        term_count: How many glossary terms it has.
    """

    title: str
    aliases: tuple[str, ...]
    term_count: int
