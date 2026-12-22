from collections.abc import Mapping
from functools import cache

import litellm

from ..model.known_model import KnownModel

_CHAT_MODES = frozenset({"chat", "responses"})
# LiteLLM lists the price of OpenAI's code interpreter among the chat models.
_NOT_MODELS = frozenset({"container"})


def known_models(provider: str) -> tuple[KnownModel, ...]:
    """Return the chat models LiteLLM's bundled catalogue lists for a provider.

    The catalogue mixes ``model`` and ``provider/model`` names; both become ``model``.
    It is read once, from the copy installed with LiteLLM, so set
    ``LITELLM_LOCAL_MODEL_COST_MAP`` to keep LiteLLM from downloading a newer one.

    Args:
        provider: LiteLLM provider name, such as ``openai`` or ``deepseek``.

    Returns:
        Models sorted by identifier. Empty for a provider LiteLLM does not list.
    """
    return _catalogue().get(provider, ())


@cache
def _catalogue() -> dict[str, tuple[KnownModel, ...]]:
    entries: Mapping[str, Mapping[str, object]] = litellm.model_cost
    by_provider: dict[str, dict[str, KnownModel]] = {}
    for name, details in entries.items():
        provider = details.get("litellm_provider")
        if not isinstance(provider, str) or details.get("mode") not in _CHAT_MODES:
            continue
        model_id = name.removeprefix(f"{provider}/")
        if model_id in _NOT_MODELS:
            continue
        models = by_provider.setdefault(provider, {})
        # Both spellings mean one model, and nearly always agree; keep the first.
        models.setdefault(model_id, _known_model(model_id, details))
    return {
        provider: tuple(sorted(models.values(), key=lambda model: model.id))
        for provider, models in by_provider.items()
    }


def _known_model(model_id: str, details: Mapping[str, object]) -> KnownModel:
    return KnownModel(
        id=model_id,
        supports_vision=details.get("supports_vision") is True,
        max_input_tokens=_positive(details.get("max_input_tokens")),
        max_output_tokens=_positive(details.get("max_output_tokens")),
    )


def _positive(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        return None
    return value
