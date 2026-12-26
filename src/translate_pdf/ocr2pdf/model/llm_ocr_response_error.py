class LlmOcrResponseError(ValueError):
    """An invalid model response described without document content."""

    def __init__(
        self,
        reason: str,
        *,
        retryable: bool = True,
        fallbackable: bool = False,
    ) -> None:
        super().__init__(reason)
        self.retryable = retryable
        self.fallbackable = fallbackable


class RepeatedOcrOutput(LlmOcrResponseError):
    """Stop a runaway answer before attempting schema validation."""

    def __init__(self) -> None:
        super().__init__("repeated character in OCR response", retryable=False)


class TruncatedOcrOutput(LlmOcrResponseError):
    """The model ran out of output tokens before completing the OCR JSON."""
