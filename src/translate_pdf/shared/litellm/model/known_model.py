from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class KnownModel:
    """A chat model that LiteLLM knows for one provider.

    Attributes:
        id: Model identifier without the provider prefix, such as ``gpt-4o-mini``.
        supports_vision: Whether the model reads images, which LLM OCR needs.
        max_input_tokens: Context window, when LiteLLM knows it.
        max_output_tokens: Largest answer, when LiteLLM knows it.
    """

    id: str
    supports_vision: bool
    max_input_tokens: int | None
    max_output_tokens: int | None
