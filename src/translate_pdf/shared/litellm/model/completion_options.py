from typing import TypedDict

import openai
from litellm.llms.custom_httpx.http_handler import HTTPHandler


class CompletionOptions(TypedDict, total=False):
    max_tokens: int
    num_ctx: int
    temperature: float
    think: bool
    thinking: dict[str, str]
    client: openai.OpenAI | HTTPHandler
