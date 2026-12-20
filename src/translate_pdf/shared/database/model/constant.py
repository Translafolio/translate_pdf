from datetime import timedelta

# The length of the cache_scope columns.
CACHE_SCOPE_MAX_LENGTH = 255
OCR_CACHE_VERSION = 5
# A cached result that is read again is marked as used at most this often.
CACHE_USE_INTERVAL = timedelta(days=1)
