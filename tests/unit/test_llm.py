import json
from types import SimpleNamespace

import anthropic
import httpx
import pytest

from grounded_rag.config import Settings
from grounded_rag.llm import (
    AnthropicLLM,
    BudgetedLLM,
    BudgetExceeded,
    LLMError,
    LLMRefusal,
    MockLLM,
    OpenAICompatibleLLM,
    build_llm,
)

OK = {
    "choices": [{"message": {"content": "hi"}, "finish_reason": "length"}],
    "usage": {"prompt_tokens": 7, "completion_tokens": 2},
}


def client(handler, **overrides) -> OpenAICompatibleLLM:
    settings = Settings(llm_model="m", llm_api_key="k", **overrides)
    return OpenAICompatibleLLM(settings, httpx.MockTransport(handler), sleep=lambda _: None)


def test_request_and_usage():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content), auth=request.headers["authorization"])
        seen["path"] = request.url.path
        return httpx.Response(200, json=OK)

    response = client(handler, llm_native_json_schema=True).complete("s", "u", {"type": "object"})
    assert (response.input_tokens, response.output_tokens, response.truncated) == (7, 2, True)
    assert seen["path"] == "/v1/chat/completions"
    assert seen["auth"] == "Bearer k"
    assert seen["temperature"] == 0
    assert seen["response_format"]["json_schema"]["schema"] == {"type": "object"}


@pytest.mark.parametrize("failure", [429, 503, "connect"])
def test_transient_failures_are_retried(failure):
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) < 3:
            if failure == "connect":
                raise httpx.ConnectError("down")
            return httpx.Response(failure)
        return httpx.Response(200, json=OK)

    assert client(handler).complete("s", "u", {}).text == "hi"
    assert len(calls) == 3


@pytest.mark.parametrize(
    ("response", "calls_expected"),
    [(httpx.Response(401), 1), (httpx.Response(500), 3), (httpx.Response(200, json={}), 1),
     (httpx.Response(200, text="<html>"), 1)],
)  # fmt: skip
def test_permanent_failures_raise(response, calls_expected):
    calls = []

    def handler(request):
        calls.append(1)
        return response

    with pytest.raises(LLMError):
        client(handler).complete("s", "u", {})
    assert len(calls) == calls_expected


def test_budget_stops_calls():
    llm = BudgetedLLM(MockLLM(), 1)
    llm.complete("", "<question>x</question>", {})
    with pytest.raises(BudgetExceeded):
        llm.complete("", "<question>x</question>", {})


def anthropic_llm(stop_reason="end_turn", seen=None, status=200) -> AnthropicLLM:
    """Uses real SDK response types with a stubbed client."""
    body = {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "m",
        "content": [{"type": "text", "text": "{}"}], "stop_reason": stop_reason,
        "stop_sequence": None, "usage": {"input_tokens": 5, "output_tokens": 3},
    }  # fmt: skip

    class Messages:
        def create(self, **kwargs):
            if seen is not None:
                seen.update(kwargs)
            if status != 200:
                raise anthropic.APIConnectionError(request=SimpleNamespace())
            return anthropic.types.Message.model_validate(body)

    return AnthropicLLM(Settings(llm_model="m"), client=SimpleNamespace(messages=Messages()))


def test_anthropic_request_has_schema_and_no_sampling_parameters():
    seen = {}
    response = anthropic_llm(seen=seen).complete("sys", "user", {"type": "object"})
    assert (response.text, response.input_tokens, response.output_tokens) == ("{}", 5, 3)
    assert seen["output_config"]["format"]["type"] == "json_schema"
    assert not {"temperature", "top_p", "top_k"} & set(seen)


def test_anthropic_refusal_and_connection_errors():
    with pytest.raises(LLMRefusal):
        anthropic_llm(stop_reason="refusal").complete("s", "u", {})
    with pytest.raises(LLMError, match="cannot reach"):
        anthropic_llm(status=0).complete("s", "u", {})


def test_factory(settings):
    assert build_llm(settings).model == "mock-extractive"
    with pytest.raises(ValueError, match="RAG_LLM_MODEL"):
        build_llm(settings.model_copy(update={"llm_provider": "openai-compatible"}))
    with pytest.raises(ValueError, match="RAG_LLM_MODEL"):
        build_llm(settings.model_copy(update={"llm_provider": "anthropic"}))
