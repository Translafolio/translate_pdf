MAX_PDF_SIZE_MIB = 200
MAX_PDF_SIZE_BYTES = MAX_PDF_SIZE_MIB * 1024 * 1024
MAX_PDF_PAGE_COUNT = 1500
# PostgreSQL reads a PDF as hexadecimal text, twice its size, in a buffer that can't
# grow past 512 MiB. This leaves some room below that limit.
MAX_OUTPUT_PDF_SIZE_MIB = 250
MAX_OUTPUT_PDF_SIZE_BYTES = MAX_OUTPUT_PDF_SIZE_MIB * 1024 * 1024
PDF_HEADER_PATTERN = rb"%PDF-(?:1\.[0-7]|2\.0)[ \t]*[\r\n]"
PDF_HEADER_READ_SIZE = 32
PDF_TRAILER_READ_SIZE = 4096
PDF_EOF_MARKER = b"%%EOF"
PDF_WHITESPACE = b"\x00\t\n\f\r "
# First-page previews for lists of documents: small JPEGs, drawn once.
PDF_PREVIEW_WIDTH_PX = 480
PDF_PREVIEW_MAX_HEIGHT_PX = 1440
PDF_PREVIEW_JPEG_QUALITY = 80
PDF_POINTS_PER_INCH = 72
# PDF tools: saved files share objects and are packed, but keep their contents.
PDF_GARBAGE_LEVEL = 3
PDF_COMPRESSED_GARBAGE_LEVEL = 4
# Kinds of page resources that can hold content of other pages. Color spaces aren't
# listed, as some apply without being named.
PDF_DROPPED_RESOURCES = ("Font", "Pattern", "Properties", "XObject")
# Compression only touches 8-bit gray and RGB pictures. Others (1-bit scans, palettes,
# spot colours, CMYK) can't be stored as JPEG without visible damage.
# An empty filter means that the pixels are stored as they are.
COMPRESSIBLE_IMAGE_FILTERS = ("", "DCTDecode", "FlateDecode")
COMPRESSIBLE_IMAGE_COLOR_SPACES = (
    "CalGray",
    "CalRGB",
    "DeviceGray",
    "DeviceRGB",
    "ICCBased",
)
# Pictures slightly above the wanted density keep their pixels, as resampling blurs them.
IMAGE_DOWNSAMPLE_TOLERANCE = 1.2
# Fonts are only cut down when these many pages, spread over the PDF, look the same after.
FONT_CHECK_PAGE_COUNT = 20
FONT_CHECK_DPI = 50
IMAGE_REDUCING_GAP = 3.0
# A picture is only replaced when that saves at least a tenth of its size.
IMAGE_MAX_COMPRESSED_RATIO = 0.9
# Larger pictures are refused, or left alone, before their pixels are decoded.
MAX_IMAGE_PIXELS = 100_000_000
# Pictures to PDF. Page sizes are in points, in portrait.
PAGE_SIZE_POINTS = {
    "a4": (595.276, 841.89),
    "letter": (612.0, 792.0),
    "legal": (612.0, 1008.0),
}
# Margins are parts of the page's width.
PAGE_MARGIN_RATIOS = {"none": 0.0, "small": 0.05, "large": 0.1}
PAGE_IMAGE_FORMATS = ("PNG", "JPEG", "WEBP")
PAGE_IMAGE_JPEG_QUALITY = 95
PAGE_IMAGE_JPEG_SUBSAMPLING = 0
PAGE_IMAGE_PNG_COMPRESSION = 1
EXIF_ORIENTATION_TAG = 0x0112
# How each EXIF orientation moves the unit square that a PDF draws a picture in.
EXIF_ORIENTATION_MATRICES = {
    1: (1, 0, 0, 1, 0, 0),
    2: (-1, 0, 0, 1, 1, 0),
    3: (-1, 0, 0, -1, 1, 1),
    4: (1, 0, 0, -1, 0, 1),
    5: (0, -1, -1, 0, 1, 1),
    6: (0, -1, 1, 0, 0, 1),
    7: (0, 1, 1, 0, 0, 0),
    8: (0, 1, -1, 0, 1, 0),
}
CLOCKWISE_QUARTER_TURN_MATRIX = EXIF_ORIENTATION_MATRICES[6]

JPEG_START_OF_IMAGE = 0xD8
JPEG_END_OF_IMAGE = 0xD9
JPEG_STANDALONE_MARKERS = frozenset({0x01, JPEG_START_OF_IMAGE})
JPEG_COMMENT = 0xFE
JPEG_APPLICATION_DATA = range(0xE0, 0xF0)
# Application data that decides how the colors look, by marker and how it begins.
JPEG_COLOR_DATA = {
    0xE0: b"JFIF\0",
    0xE2: b"ICC_PROFILE\0",
    0xEE: b"Adobe",
}
