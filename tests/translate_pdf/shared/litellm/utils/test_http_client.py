from collections.abc import Iterator

import openai
import pytest
from litellm.llms.custom_httpx.http_handler import HTTPHandler

from translate_pdf.shared.litellm.model.llm_config import LlmConfig
from translate_pdf.shared.litellm.utils import http_client

API_BASE = "https://llm.example.com/v1"


@pytest.fixture(autouse=True)
def _fresh_clients() -> Iterator[None]:
    """Keep shared clients from leaking between tests."""
    http_client._openai_http_client.cache_clear()
    http_client._http_handler.cache_clear()
    yield
    http_client._openai_http_client.cache_clear()
    http_client._http_handler.cache_clear()


def _record_handlers(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, bool]]:
    created: list[dict[str, bool]] = []

    def create(**options: bool) -> HTTPHandler:
        created.append(options)
        return HTTPHandler(**options)

    monkeypatch.setattr(http_client, "HTTPHandler", create)
    return created


def test_default_connection_rules_need_no_client() -> None:
    assert http_client.build_model_client(LlmConfig("openai/custom")) is None


def test_openai_models_get_an_openai_client_with_the_configured_rules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[dict[str, bool]] = []
    create_client = openai.DefaultHttpxClient

    def create(**options: bool) -> openai.DefaultHttpxClient:
        created.append(options)
        return create_client(**options)

    monkeypatch.setattr(http_client.openai, "DefaultHttpxClient", create)
    config = LlmConfig(
        "openai/custom",
        api_base=API_BASE,
        api_key="secret",
        verify_tls=False,
        follow_redirects=False,
    )

    client = http_client.build_model_client(config)
    http_client.build_model_client(config)

    assert isinstance(client, openai.OpenAI)
    assert client.api_key == "secret"
    assert str(client.base_url).rstrip("/") == API_BASE
    assert client.max_retries == 0
    # The second client shares the connections of the first.
    assert created == [{"verify": False, "follow_redirects": False}]


def test_other_providers_get_a_shared_handler_per_set_of_rules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created = _record_handlers(monkeypatch)
    unverified = LlmConfig("ollama_chat/model", verify_tls=False)

    client = http_client.build_model_client(unverified)

    assert isinstance(client, HTTPHandler)
    assert http_client.build_model_client(unverified) is client
    assert (
        http_client.build_model_client(
            LlmConfig("ollama_chat/model", follow_redirects=False)
        )
        is not client
    )
    assert created == [
        {"ssl_verify": False, "follow_redirects": True},
        {"ssl_verify": True, "follow_redirects": False},
    ]


def test_openai_models_on_the_responses_api_get_a_handler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created = _record_handlers(monkeypatch)
    monkeypatch.setattr(
        http_client,
        "responses_api_bridge_check",
        lambda model, provider: ({"mode": "responses"}, model),
    )

    client = http_client.build_model_client(
        LlmConfig("openai/custom", api_key="secret", verify_tls=False)
    )

    assert isinstance(client, HTTPHandler)
    assert created == [{"ssl_verify": False, "follow_redirects": True}]
