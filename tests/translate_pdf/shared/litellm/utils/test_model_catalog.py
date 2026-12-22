from collections.abc import Iterator

import pytest

from translate_pdf.shared.litellm.model.known_model import KnownModel
from translate_pdf.shared.litellm.utils import model_catalog
from translate_pdf.shared.litellm.utils.model_catalog import known_models


@pytest.fixture(autouse=True)
def model_cost(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, dict[str, object]]]:
    """Replace LiteLLM's catalogue; the cached copy must not cross tests."""
    entries: dict[str, dict[str, object]] = {}
    monkeypatch.setattr(model_catalog.litellm, "model_cost", entries)
    model_catalog._catalogue.cache_clear()
    yield entries
    model_catalog._catalogue.cache_clear()


def test_lists_the_details_of_a_model(model_cost: dict[str, dict[str, object]]) -> None:
    model_cost["openai/gpt"] = {
        "litellm_provider": "openai",
        "mode": "chat",
        "supports_vision": True,
        "max_input_tokens": 128000,
        "max_output_tokens": 1,
    }

    assert known_models("openai") == (
        KnownModel(
            id="gpt",
            supports_vision=True,
            max_input_tokens=128000,
            max_output_tokens=1,
        ),
    )


@pytest.mark.parametrize("names", [("gpt", "openai/gpt"), ("openai/gpt", "gpt")])
def test_both_spellings_become_one_model_and_the_first_wins(
    model_cost: dict[str, dict[str, object]], names: tuple[str, str]
) -> None:
    for limit, name in enumerate(names, start=1):
        model_cost[name] = {
            "litellm_provider": "openai",
            "mode": "chat",
            "max_input_tokens": limit,
        }

    models = known_models("openai")

    assert [(model.id, model.max_input_tokens) for model in models] == [("gpt", 1)]


def test_removes_only_the_prefix_of_the_models_own_provider(
    model_cost: dict[str, dict[str, object]],
) -> None:
    model_cost["openrouter/openai/gpt"] = {
        "litellm_provider": "openrouter",
        "mode": "chat",
    }
    model_cost["openai/gpt"] = {"litellm_provider": "openai", "mode": "chat"}

    assert [model.id for model in known_models("openrouter")] == ["openai/gpt"]
    assert [model.id for model in known_models("openai")] == ["gpt"]


def test_keeps_only_chat_modes(model_cost: dict[str, dict[str, object]]) -> None:
    for mode in ("chat", "responses", "completion", "embedding", "image_generation", None):
        model_cost[f"{mode}-model"] = {"litellm_provider": "openai", "mode": mode}
    model_cost["no-mode-model"] = {"litellm_provider": "openai"}

    assert [model.id for model in known_models("openai")] == [
        "chat-model",
        "responses-model",
    ]


def test_skips_the_price_of_the_code_interpreter(
    model_cost: dict[str, dict[str, object]],
) -> None:
    model_cost["openai/container"] = {"litellm_provider": "openai", "mode": "chat"}
    model_cost["gpt"] = {"litellm_provider": "openai", "mode": "chat"}

    assert [model.id for model in known_models("openai")] == ["gpt"]


def test_skips_entries_without_a_text_provider(
    model_cost: dict[str, dict[str, object]],
) -> None:
    model_cost["missing"] = {"mode": "chat"}
    model_cost["null"] = {"litellm_provider": None, "mode": "chat"}
    model_cost["list"] = {"litellm_provider": ["openai"], "mode": "chat"}
    model_cost["valid"] = {"litellm_provider": "openai", "mode": "chat"}

    assert [model.id for model in known_models("openai")] == ["valid"]


def test_sorts_models_by_identifier(model_cost: dict[str, dict[str, object]]) -> None:
    for name in ("openai/c", "a", "openai/b"):
        model_cost[name] = {"litellm_provider": "openai", "mode": "chat"}

    assert [model.id for model in known_models("openai")] == ["a", "b", "c"]


def test_unknown_provider_has_no_models(
    model_cost: dict[str, dict[str, object]],
) -> None:
    model_cost["gpt"] = {"litellm_provider": "openai", "mode": "chat"}

    assert known_models("unknown") == ()


@pytest.mark.parametrize("limit", [None, True, False, 0, -1, 4096.0, "4096"])
def test_ignores_token_limits_that_are_not_positive_integers(
    model_cost: dict[str, dict[str, object]], limit: object
) -> None:
    model_cost["gpt"] = {
        "litellm_provider": "openai",
        "mode": "chat",
        "max_input_tokens": limit,
        "max_output_tokens": limit,
    }

    (model,) = known_models("openai")

    assert model.max_input_tokens is None
    assert model.max_output_tokens is None


@pytest.mark.parametrize("supports_vision", [None, False, 1, "true"])
def test_vision_support_must_be_true(
    model_cost: dict[str, dict[str, object]], supports_vision: object
) -> None:
    model_cost["gpt"] = {
        "litellm_provider": "openai",
        "mode": "chat",
        "supports_vision": supports_vision,
    }

    (model,) = known_models("openai")

    assert model.supports_vision is False


def test_missing_details_are_unknown(
    model_cost: dict[str, dict[str, object]],
) -> None:
    model_cost["gpt"] = {"litellm_provider": "openai", "mode": "chat"}

    assert known_models("openai") == (KnownModel("gpt", False, None, None),)


def test_reads_the_catalogue_once(model_cost: dict[str, dict[str, object]]) -> None:
    model_cost["first"] = {"litellm_provider": "openai", "mode": "chat"}
    models = known_models("openai")
    model_cost["second"] = {"litellm_provider": "openai", "mode": "chat"}

    assert known_models("openai") is models
