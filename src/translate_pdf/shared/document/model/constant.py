# Marks in the text of a document block. Scripts, and words in another style than
# their block, use the HTML tags of the same name. An inline formula states where its
# printed form is, so that it can be copied.
STYLE_TAGS = ("sub", "sup", "i", "b")
FORMULA_MARK_PATTERN = (
    r'<formula box="(?P<box>-?[\d.]+(?:,-?[\d.]+){3})" '
    r'baseline="(?P<baseline>-?[\d.]+)">(?P<text>.*?)</formula>'
)

# Font names by style. Symbol fonts report a style that says nothing about the text.
BOLD_FONT_PATTERN = r"bold|black|heavy|medi|demi|cmbx|bd\b"
ITALIC_FONT_PATTERN = r"ital|obli|slant|cmti|cmmi"
SYMBOL_FONT_PATTERN = r"cmb?sy|cmex|ms[ab]m|eu[fs]m|^symbol|stmary|wasy"
VARIABLE_FONT_PATTERN = r"cmmi|lmmathitalic|math.?ital|mtmi|cambria ?math"

# The dots that lead from an entry of a table of contents to its page number.
DOT_LEADER_PATTERN = r"(?:\s?[.\u00b7_\u2026]){5,}"
