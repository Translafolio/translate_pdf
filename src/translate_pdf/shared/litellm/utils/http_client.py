"""HTTP clients for models that need their own connection rules."""

from functools import lru_cache

import litellm
import openai
from litellm.llms.custom_httpx.http_handler import HTTPHandler
from litellm.responses.bridge_check import responses_api_bridge_check

from ..model.constant import OPENAI_PROVIDER
from ..model.llm_config import LlmConfig


def build_model_client(config: LlmConfig) -> openai.OpenAI | HTTPHandler | None:
    """Return a client for non-default connection rules, or None for the default.

    LiteLLM applies its per-request TLS option to only some providers and always
    follows redirects, so those rules need a client of their own. It is used for
    this model alone, which leaves every other connection verified.
    """
    if config.verify_tls and config.follow_redirects:
        return None
    model, provider, _, _ = litellm.get_llm_provider(
        model=config.model, api_base=config.resolved_api_base
    )
    if provider == OPENAI_PROVIDER and not _uses_responses_api(model, provider):
        return openai.OpenAI(
            api_key=config.api_key,
            base_url=config.resolved_api_base,
            max_retries=0,
            http_client=_openai_http_client(config.verify_tls, config.follow_redirects),
        )
    return _http_handler(config.verify_tls, config.follow_redirects)


def _uses_responses_api(model: str, provider: str) -> bool:
    """Tell whether LiteLLM sends this model to OpenAI's Responses API.

    That path silently ignores an OpenAI client and only accepts an HTTPHandler.
    """
    model_info, _ = responses_api_bridge_check(model, provider)
    return model_info.get("mode") == "responses"


@lru_cache
def _openai_http_client(verify_tls: bool, follow_redirects: bool) -> openai.DefaultHttpxClient:
    """Share connections between requests that use the same rules."""
    return openai.DefaultHttpxClient(verify=verify_tls, follow_redirects=follow_redirects)


@lru_cache
def _http_handler(verify_tls: bool, follow_redirects: bool) -> HTTPHandler:
    """Share connections between requests that use the same rules."""
    return HTTPHandler(ssl_verify=verify_tls, follow_redirects=follow_redirects)
