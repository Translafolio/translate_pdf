from .llm_model import LlmModel

OPENAI_PROVIDER = "openai"
DEFAULT_OLLAMA_API_BASE = "http://localhost:11434"
DEFAULT_DEEPSEEK_API_BASE = "https://api.deepseek.com"
API_KEY_ENVIRONMENT_PATTERN = r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}"
LLM_CONFIG_KEYS = frozenset(
    {"model", "api_base", "API_KEY_LLM", "context_window_tokens", "max_output_tokens"}
)
# Claude 5.5 models reject a non-default temperature, and turn thinking off
# with a different setting each: Haiku accepts "disabled", Sonnet only
# "between_tools", which skips thinking outside tool calls.
ANTHROPIC_DEFAULT_SAMPLING_MODELS = frozenset(
    {LlmModel.ANTHROPIC_CLAUDE_HAIKU_5_5, LlmModel.ANTHROPIC_CLAUDE_SONNET_5_5}
)
ANTHROPIC_THINKING_OFF: dict[str, dict[str, str]] = {
    LlmModel.ANTHROPIC_CLAUDE_HAIKU_5_5: {"type": "disabled"},
    LlmModel.ANTHROPIC_CLAUDE_SONNET_5_5: {"type": "between_tools"},
}
