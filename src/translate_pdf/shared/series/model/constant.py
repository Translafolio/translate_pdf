SERIES_TITLE_MAX_LENGTH = 255
# A guessed title must be at least this similar to a known title or alias.
SERIES_MINIMUM_MATCH_SCORE = 0.85
# Two series scoring within this margin of each other make the guess ambiguous.
SERIES_AMBIGUOUS_SCORE_MARGIN = 0.02
# Shorter guesses, once spaces are removed, are too unspecific to match.
SERIES_MINIMUM_GUESS_LENGTH = 2

# Bracketed segments of a file name, such as [Group], (2024) or 【RAW】.
SERIES_BRACKETED_PATTERN = r"[\[(（{【「『].*?[\])）}】」』]"
# Chapter, volume and page markers, in Latin and CJK scripts.
SERIES_NUMBERING_PATTERNS = (
    (
        r"\b(?:vol|volume|v|ch|chap|chapter|c|ep|episode|page|pg|p|part|pt|tome|tomo"
        r"|cap|capitulo|capitolo|band)\s*\d+"
    ),
    r"第\s*\d+\s*[話话巻卷章回集]",
    r"\d+\s*(?:話|话|巻|卷|章|回|集|화|권|장)",
    r"\d+",
)
# Language, release and source tags that file names often carry.
SERIES_TAG_PATTERN = (
    r"\b(?:jp|jpn|ja|raw|raws|kr|kor|ko|cn|chs|cht|zh|tw|eng|en|es|spa|ar"
    r"|scan|scans|scanlation|digital|hq|final)\b"
)
