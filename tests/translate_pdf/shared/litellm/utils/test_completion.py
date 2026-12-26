import pytest

from translate_pdf.shared.litellm.model.llm_config import LlmConfig
from translate_pdf.shared.litellm.utils import completion

SCHEMA = {"type": "json_schema", "json_schema": {"schema": {"type": "object"}}}


def test_schema_instruction_decides_when_to_attach_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(completion.litellm, "supports_response_schema", lambda model: True)
    assert completion.schema_instruction("model", {"type": "json_object"}) == ""
    assert completion.schema_instruction("ollama/model", SCHEMA) == ""
    assert completion.schema_instruction("ollama_chat/model", SCHEMA) == ""
    assert completion.schema_instruction("openai/model", SCHEMA) == ""
    assert completion.schema_instruction("deepseek/model", SCHEMA).startswith("Return JSON")
    monkeypatch.setattr(completion.litellm, "supports_response_schema", lambda model: False)
    instruction = completion.schema_instruction("custom/model", SCHEMA)
    assert '"type":"object"' in instruction


def test_complete_configures_provider_options_and_records_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeModelResponse:
        usage = None

    monkeypatch.setattr(completion.litellm, "ModelResponse", FakeModelResponse)
    response = FakeModelResponse()
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(completion.litellm, "supports_response_schema", lambda model: False)

    def respond(**kwargs: object) -> FakeModelResponse:
        calls.append(kwargs)
        return response

    monkeypatch.setattr(completion.litellm, "completion", respond)
    config = LlmConfig(
        "ollama_chat/model", context_window_tokens=5000, max_output_tokens=500
    )
    assert completion.complete(config, [{"role": "user", "content": "hi"}], SCHEMA, disable_thinking=True) is response
    assert calls[-1]["num_ctx"] == 5000
    assert calls[-1]["think"] is False
    assert calls[-1]["max_tokens"] == 500
    assert calls[-1]["response_format"] == SCHEMA
    assert len(calls[-1]["messages"]) == 1

    completion.complete(LlmConfig("ollama/model"), [], {"type": "json_object"})
    assert "num_ctx" not in calls[-1]
    assert "think" not in calls[-1]
    deepseek = LlmConfig("deepseek/model", max_output_tokens=200)
    completion.complete(deepseek, [], SCHEMA, disable_thinking=True)
    assert calls[-1]["thinking"] == {"type": "disabled"}
    assert calls[-1]["response_format"] == {"type": "json_object"}
    completion.complete(LlmConfig("deepseek/model"), [], {"type": "json_object"})
    assert "thinking" not in calls[-1]
    assert calls[-1]["response_format"] == {"type": "json_object"}
    custom = LlmConfig("custom/model")
    completion.complete(custom, [], SCHEMA)
    assert len(calls[-1]["messages"]) == 1
    assert 'Return JSON matching this schema:' in calls[-1]["messages"][0]["content"]
    normal = LlmConfig("openai/model")
    completion.complete(normal, [], {"type": "json_object"})
    assert "thinking" not in calls[-1]
    assert calls[-1]["temperature"] == 0
    haiku = LlmConfig("anthropic/claude-haiku-5-5")
    completion.complete(haiku, [], {"type": "json_object"}, disable_thinking=True)
    assert calls[-1]["thinking"] == {"type": "disabled"}
    assert "temperature" not in calls[-1]
    sonnet = LlmConfig("anthropic/claude-sonnet-5-5")
    completion.complete(sonnet, [], {"type": "json_object"}, disable_thinking=True)
    assert calls[-1]["thinking"] == {"type": "between_tools"}
    completion.complete(sonnet, [], {"type": "json_object"})
    assert "thinking" not in calls[-1]
    monkeypatch.setattr(completion.litellm, "completion", lambda **kwargs: {})
    with pytest.raises(TypeError, match="unexpected response type"):
        completion.complete(normal, [], {"type": "json_object"})


def test_count_tokens_delegates_to_litellm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(completion.litellm, "token_counter", lambda **kwargs: 12.0)
    assert completion.count_tokens("model", "text") == 12


def test_complete_passes_a_client_only_for_custom_connection_rules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeModelResponse:
        usage = None

    calls: list[dict[str, object]] = []

    def respond(**kwargs: object) -> FakeModelResponse:
        calls.append(kwargs)
        return FakeModelResponse()

    client = object()
    monkeypatch.setattr(completion.litellm, "ModelResponse", FakeModelResponse)
    monkeypatch.setattr(completion.litellm, "completion", respond)
    monkeypatch.setattr(
        completion,
        "build_model_client",
        lambda config: None if config.verify_tls else client,
    )

    completion.complete(LlmConfig("openai/model"), [], {"type": "json_object"})
    completion.complete(
        LlmConfig("openai/model", verify_tls=False), [], {"type": "json_object"}
    )

    assert "client" not in calls[0]
    assert calls[1]["client"] is client


@pytest.mark.parametrize("cancel", [True, False])
def test_stream_closes_and_records_usage_on_completion_or_abort(monkeypatch: pytest.MonkeyPatch, cancel: bool) -> None:
    from types import SimpleNamespace

    from translate_pdf.shared.litellm.utils.token_usage import track_token_usage

    class Stream:
        closed = False

        def __iter__(self):
            yield SimpleNamespace(choices=[])
            yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="abc"))])
            if cancel:
                pytest.fail("consumed the stream after cancellation")

        def close(self):
            self.closed = True

    stream = Stream()
    monkeypatch.setattr(completion, "CustomStreamWrapper", Stream)
    monkeypatch.setattr(completion.litellm, "completion", lambda **options: stream)
    response = completion.litellm.ModelResponse(usage=completion.litellm.Usage(prompt_tokens=5, completion_tokens=1))
    monkeypatch.setattr(completion.litellm, "stream_chunk_builder", lambda chunks: response)

    def observe(text: str) -> None:
        assert text == "abc"
        if cancel:
            raise ValueError("aborted")

    config = LlmConfig("deepseek/model")
    with track_token_usage() as usage:
        if cancel:
            with pytest.raises(ValueError, match="aborted"):
                completion.complete(config, [], SCHEMA, on_text=observe)
        else:
            assert completion.complete(config, [], SCHEMA, on_text=observe) is response
    assert stream.closed
    assert usage.snapshot()["calls"] == 1
    assert usage.snapshot()["reportedCalls"] == int(not cancel)
