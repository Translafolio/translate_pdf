"""Common LiteLLM model identifiers for editor completion."""

from enum import StrEnum


class LlmModel(StrEnum):
    """Frequently used model identifiers with IDE autocomplete support.

    These values are convenience suggestions, not a closed registry. Any
    provider-specific LiteLLM model identifier can also be supplied as a
    string.
    """

    OPENAI_GPT_6_LUNA = "openai/gpt-6-luna"
    OPENAI_GPT_4O_MINI = "openai/gpt-4o-mini"
    ANTHROPIC_CLAUDE_SONNET_4_5 = "anthropic/claude-sonnet-4-5"
    ANTHROPIC_CLAUDE_HAIKU_5_5 = "anthropic/claude-haiku-5-5"
    ANTHROPIC_CLAUDE_SONNET_5_5 = "anthropic/claude-sonnet-5-5"
    OLLAMA_GEMMA3_4B = "ollama_chat/gemma3:4b"
    OLLAMA_GEMMA3_12B = "ollama_chat/gemma3:12b"
    OLLAMA_GEMMA4_12B = "ollama_chat/gemma4:12b"
    OLLAMA_QWEN3_5_4B = "ollama_chat/qwen3.5:4b"
    OLLAMA_QWEN3_VL_8B = "ollama_chat/qwen3-vl:8b"
    OLLAMA_QWEN3_VL_30B = "ollama_chat/qwen3-vl:30b"
    OLLAMA_QWEN2_5_VL_7B = "ollama_chat/qwen2.5vl:7b"
    OLLAMA_QWEN4_35B_A3B_Q4 = "ollama_chat/qwen4:35b-a3b-q4_K_M"
    # Community build, pruned and text-only: not usable for OCR or lettering.
    OLLAMA_QWEN4_35B_A3B_IQ2_TEXT = (
        "ollama_chat/hf.co/Privoid-ai/Qwen4-35B-A3B-12GB-VRAM-GGUF:IQ2_S"
    )
    OLLAMA_TRANSLATEGEMMA_12B = "ollama_chat/translategemma:12b"
    DEEPSEEK_FLASH = "deepseek/deepseek-flash-latest"
    DEEPSEEK_PRO = "deepseek/deepseek-pro-latest"
