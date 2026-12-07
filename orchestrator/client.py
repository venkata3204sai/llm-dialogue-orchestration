"""LLM client abstraction.

The solver and eval depend on the `LLMClient` protocol, not on Ollama. `OllamaClient` is the real
implementation; tests pass a `FakeClient` with scripted replies. Because `Protocol` is structural,
the fake needs no inheritance and the tests never import or reach the Ollama server.
"""

import time
from dataclasses import dataclass
from typing import Any, Protocol

import ollama

from orchestrator.config import KEEP_ALIVE, OLLAMA_HOST


@dataclass(frozen=True)
class ChatResult:
    text: str
    latency_s: float  # wall-clock seconds measured by us, including any queueing and model loading
    eval_count: int | None  # tokens generated, as reported by the backend
    load_s: float = 0.0  # part of latency_s spent loading the model (backend-reported)


class LLMClient(Protocol):
    def chat(self, model: str, messages: list[dict[str, str]], options: dict[str, Any]) -> ChatResult: ...


class OllamaClient:
    """Non-streaming wrapper around `ollama.Client`.

    Latency is timed on our side with `perf_counter` rather than taken from Ollama's
    `total_duration`, because what matters is what the caller waits. That includes time spent queued
    when two models share the CPU. The model is unloaded after each call (`keep_alive`, see config.KEEP_ALIVE)
    so every reply is reproducible; the load time is returned separately so it can be excluded from latency.
    """

    def __init__(self, host: str = OLLAMA_HOST, keep_alive: float | str = KEEP_ALIVE) -> None:
        self._client = ollama.Client(host=host)
        self._keep_alive = keep_alive

    def chat(self, model: str, messages: list[dict[str, str]], options: dict[str, Any]) -> ChatResult:
        start = time.perf_counter()
        response = self._client.chat(
            model=model, messages=messages, options=options, stream=False, keep_alive=self._keep_alive
        )
        latency_s = time.perf_counter() - start
        return ChatResult(
            text=response.message.content or "",
            latency_s=latency_s,
            eval_count=response.eval_count,
            load_s=(response.load_duration or 0) / 1e9,  # Ollama reports nanoseconds
        )
