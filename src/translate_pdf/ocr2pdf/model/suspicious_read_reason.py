from enum import StrEnum


class SuspiciousReadReason(StrEnum):
    """Why an OCR reading of a text region looks wrong."""

    EMPTY = "empty"
    INVALID_CHARACTERS = "invalid_characters"
    UNEXPECTED_SCRIPT = "unexpected_script"
    PARTIAL_READ = "partial_read"
    # A sound effect read as a series name, which the name hints can cause.
    NAME_IN_SOUND_EFFECT = "name_in_sound_effect"
