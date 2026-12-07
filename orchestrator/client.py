"""LLM client abstraction.

The solver and eval depend on the `LLMClient` protocol, not on Ollama. `OllamaClient` is the real
implementation; tests pass a `FakeClient` with scripted replies. Because `Protocol` is structural,
the fake needs no inheritance and the tests never import or reach the Ollama server.
"""

import time
from dataclasses import dataclass
from typing import Any, Protocol

import ollama

from orchestrator.config import OLLAMA_HOST


@dataclass(frozen=True)
class ChatResult:
    text: str
    latency_s: float  # wall-clock seconds measured by us, including any queueing
    eval_count: int | None  # tokens generated, as reported by the backend


class LLMClient(Protocol):
    def chat(self, model: str, messages: list[dict[str, str]], options: dict[str, Any]) -> ChatResult: ...


class OllamaClient:
    """Non-streaming wrapper around `ollama.Client`.

    Latency is timed on our side with `perf_counter` rather than taken from Ollama's
    `total_duration`, because what matters is what the caller waits. That includes time spent queued
    when two models share the CPU.
    """

    def __init__(self, host: str = OLLAMA_HOST) -> None:
        self._client = ollama.Client(host=host)

    def chat(self, model: str, messages: list[dict[str, str]], options: dict[str, Any]) -> ChatResult:
        start = time.perf_counter()
        response = self._client.chat(model=model, messages=messages, options=options, stream=False)
        latency_s = time.perf_counter() - start
        return ChatResult(
            text=response.message.content or "",
            latency_s=latency_s,
            eval_count=response.eval_count,
        )
