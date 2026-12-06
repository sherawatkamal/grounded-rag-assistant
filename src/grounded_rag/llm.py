"""Model providers behind one small interface, with limits and usage accounting."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from threading import Lock
from typing import Any, Protocol

import anthropic
import httpx
from pydantic import BaseModel

from grounded_rag.config import Settings


class LLMError(RuntimeError):
    """The provider could not produce a response."""


class LLMRefusal(LLMError):
    """The provider declined the request."""


class BudgetExceeded(LLMError):
    """The configured number of model calls was used up."""


class LLMResponse(BaseModel):
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    truncated: bool = False


class LLM(Protocol):
    model: str

    def complete(self, system: str, user: str, schema: dict[str, Any]) -> LLMResponse: ...


class OpenAICompatibleLLM:
    """Works with servers exposing ``/chat/completions`` (MLX, Ollama, vLLM, hosted APIs)."""

    def __init__(
        self,
        settings: Settings,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not settings.llm_model:
            raise ValueError("RAG_LLM_MODEL is required for this provider")
        self.model = settings.llm_model
        self.settings = settings
        self.sleep = sleep
        key = settings.llm_api_key.get_secret_value()
        self.client = httpx.Client(
            base_url=settings.llm_base_url.rstrip("/") + "/",
            timeout=settings.timeout_s,
            headers={"Authorization": f"Bearer {key}"} if key else {},
            transport=transport,
        )

    def complete(self, system: str, user: str, schema: dict[str, Any]) -> LLMResponse:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": self.settings.max_tokens,
            "temperature": 0,
        }
        if self.settings.llm_native_json_schema:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "answer", "strict": True, "schema": schema},
            }
        started = time.perf_counter()
        data = self._post(body)
        try:
            choice = data["choices"][0]
            usage = data["usage"]
            return LLMResponse(
                text=choice["message"]["content"] or "",
                model=self.model,
                input_tokens=usage["prompt_tokens"],
                output_tokens=usage["completion_tokens"],
                latency_s=time.perf_counter() - started,
                truncated=choice.get("finish_reason") == "length",
            )
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("provider returned an unexpected response shape") from exc

    def _post(self, body: dict[str, Any]) -> Any:
        for attempt in range(self.settings.max_retries + 1):
            last = attempt == self.settings.max_retries
            try:
                response = self.client.post("chat/completions", json=body)
            except httpx.TransportError as exc:
                if last:
                    raise LLMError(f"cannot reach model server: {type(exc).__name__}") from exc
            else:
                if response.is_success:
                    try:
                        return response.json()
                    except json.JSONDecodeError as exc:
                        raise LLMError("provider returned invalid JSON") from exc
                retryable = response.status_code == 429 or response.status_code >= 500
                if last or not retryable:
                    raise LLMError(f"provider returned HTTP {response.status_code}")
            self.sleep(min(2.0**attempt, 10))
        raise AssertionError("unreachable")


class AnthropicLLM:
    """Official SDK. Sampling parameters are omitted: current models reject them."""

    def __init__(self, settings: Settings, client: anthropic.Anthropic | None = None) -> None:
        if not settings.llm_model:
            raise ValueError("RAG_LLM_MODEL is required for this provider")
        self.model = settings.llm_model
        self.max_tokens = settings.max_tokens
        self.client = client or anthropic.Anthropic(
            api_key=settings.llm_api_key.get_secret_value() or None,
            timeout=settings.timeout_s,
            max_retries=settings.max_retries,
        )

    def complete(self, system: str, user: str, schema: dict[str, Any]) -> LLMResponse:
        started = time.perf_counter()
        try:
            message = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config={"format": {"type": "json_schema", "schema": schema}},
            )
        except anthropic.APIStatusError as exc:
            raise LLMError(f"Anthropic API returned HTTP {exc.status_code}") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError("cannot reach the Anthropic API") from exc
        if message.stop_reason == "refusal":
            raise LLMRefusal("the model declined the request")
        return LLMResponse(
            text="".join(b.text for b in message.content if b.type == "text"),
            model=self.model,
            input_tokens=message.usage.input_tokens,
            output_tokens=message.usage.output_tokens,
            latency_s=time.perf_counter() - started,
            truncated=message.stop_reason == "max_tokens",
        )


class MockLLM:
    """Deterministic extractive stand-in for tests and keyless demos. It is not a model.

    Quotes the passage sentence sharing most words with the question, or abstains.
    """

    model = "mock-extractive"

    def complete(self, system: str, user: str, schema: dict[str, Any]) -> LLMResponse:
        question = user.rsplit("<question>", 1)[-1].removesuffix("</question>")
        wanted = {w for w in re.findall(r"[a-z0-9]{4,}", question.lower())}
        best = (0.0, 0, "")
        for number, passage in re.findall(
            r'<passage id="(\d+)"[^>]*>\n(.*?)\n</passage>', user, re.DOTALL
        ):
            for sentence in re.split(r"(?<=[.!?])\s+|\n\n", passage):
                words = set(re.findall(r"[a-z0-9]{4,}", sentence.lower()))
                score = len(wanted & words) / (len(wanted) or 1)
                if len(sentence) >= 20 and score > best[0]:
                    best = (score, int(number), sentence.strip())
        if best[0] >= 0.5:
            payload = {
                "sufficient": True,
                "answer": best[2],
                "citations": [{"source": best[1], "quote": best[2]}],
            }
        else:
            payload = {"sufficient": False, "answer": "", "citations": []}
        text = json.dumps(payload)
        return LLMResponse(
            text=text, model=self.model, input_tokens=0, output_tokens=0, latency_s=0.0
        )


class BudgetedLLM:
    """Caps completed requests to the provider. Each may be retried up to ``max_retries`` times."""

    def __init__(self, inner: LLM, max_calls: int) -> None:
        self.inner, self.max_calls, self.calls = inner, max_calls, 0
        self.lock = Lock()
        self.model = inner.model

    def complete(self, system: str, user: str, schema: dict[str, Any]) -> LLMResponse:
        with self.lock:
            if self.calls >= self.max_calls:
                raise BudgetExceeded(f"limit of {self.max_calls} model calls reached")
            self.calls += 1
        return self.inner.complete(system, user, schema)


def build_llm(settings: Settings) -> LLM:
    inner: LLM
    if settings.llm_provider == "openai-compatible":
        inner = OpenAICompatibleLLM(settings)
    elif settings.llm_provider == "anthropic":
        inner = AnthropicLLM(settings)
    else:
        inner = MockLLM()
    return BudgetedLLM(inner, settings.max_model_calls)
