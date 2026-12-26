from collections.abc import Callable
from typing import cast

import litellm
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.types.llms.openai import AllMessageValues

from ..model.completion_options import CompletionOptions
from ..model.constant import ANTHROPIC_DEFAULT_SAMPLING_MODELS, ANTHROPIC_THINKING_OFF
from ..model.llm_config import LlmConfig
from ..model.llm_usage import LlmPurpose
from .http_client import build_model_client
from .payload import compact_json
from .token_usage import CompletionResponse, record_completion_usage


def schema_instruction(model: str, response_format: dict[str, object]) -> str:
    if response_format.get("type") != "json_schema":
        return ""
    if model.startswith(("ollama/", "ollama_chat/")):
        return ""
    if not model.startswith("deepseek/") and litellm.supports_response_schema(model):
        return ""
    # JSON-mode models and unrecognized custom endpoints may only see messages.
    return "Return JSON matching this schema:\n" + compact_json(
        response_format["json_schema"]
    )


def complete(
    config: LlmConfig,
    messages: list[AllMessageValues],
    response_format: dict[str, object],
    *,
    disable_thinking: bool = False,
    purpose: LlmPurpose | None = None,
    on_text: Callable[[str], None] | None = None,
) -> litellm.ModelResponse:
    """Make a stateless request, leaving omitted token limits to the provider.

    The tokens it takes are counted under ``purpose``.
    """
    instruction = schema_instruction(config.model, response_format)
    if instruction:
        messages = [*messages, {"role": "user", "content": instruction}]
    options: CompletionOptions = {}
    if config.max_output_tokens is not None:
        options["max_tokens"] = config.max_output_tokens
    if config.model not in ANTHROPIC_DEFAULT_SAMPLING_MODELS:
        options["temperature"] = 0
    if config.model.startswith(("ollama/", "ollama_chat/")):
        if config.context_window_tokens is not None:
            options["num_ctx"] = config.context_window_tokens
        if disable_thinking:
            options["think"] = False
    elif config.model.startswith("deepseek/"):
        if disable_thinking:
            options["thinking"] = {"type": "disabled"}
        if response_format.get("type") == "json_schema":
            # DeepSeek Chat Completions supports JSON mode, not JSON Schema.
            # Include the schema as instructions and retain step-level validation.
            response_format = {"type": "json_object"}
    elif disable_thinking and config.model in ANTHROPIC_THINKING_OFF:
        options["thinking"] = ANTHROPIC_THINKING_OFF[config.model]

    client = build_model_client(config)
    if client is not None:
        options["client"] = client

    response = litellm.completion(
        model=config.model,
        api_base=config.resolved_api_base,
        api_key=config.api_key,
        messages=messages,
        response_format=response_format,
        stream=on_text is not None,
        stream_options={"include_usage": True} if on_text else None,
        num_retries=0,
        drop_params=True,
        **options,
    )
    if on_text is not None and isinstance(response, CustomStreamWrapper):
        chunks = []
        try:
            for chunk in response:
                chunks.append(chunk)
                if chunk.choices and (text := chunk.choices[0].delta.content):
                    on_text(text)
        except Exception:
            # Aborted streams normally never receive the final usage chunk.
            record_completion_usage(None, purpose)
            raise
        finally:
            response.close()
        response = litellm.stream_chunk_builder(chunks)
    if not isinstance(response, litellm.ModelResponse):
        raise TypeError("The LLM provider returned an unexpected response type")
    record_completion_usage(cast(CompletionResponse, response).usage, purpose)
    return response


def count_tokens(model: str, text: str) -> int:
    return int(litellm.token_counter(model=model, text=text))
