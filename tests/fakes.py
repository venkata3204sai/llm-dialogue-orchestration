"""Test doubles: a scripted LLM client so unit tests never touch Ollama."""

from collections import deque
from dataclasses import dataclass, field
from typing import Any

from orchestrator.client import ChatResult


@dataclass
class RecordedCall:
    model: str
    messages: list[dict[str, str]]
    options: dict[str, Any]


@dataclass
class FakeClient:
    """Returns scripted replies per model, in order, and records every call.

    Satisfies the `LLMClient` protocol structurally (no inheritance needed).
    Running out of replies raises, so an unexpected extra model call fails the test loudly.
    """

    replies: dict[str, list[str]]
    calls: list[RecordedCall] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._queues = {model: deque(texts) for model, texts in self.replies.items()}

    def chat(self, model: str, messages: list[dict[str, str]], options: dict[str, Any]) -> ChatResult:
        self.calls.append(RecordedCall(model, list(messages), dict(options)))
        queue = self._queues.get(model)
        if not queue:
            raise AssertionError(f"FakeClient: no scripted reply left for model {model!r}")
        text = queue.popleft()
        return ChatResult(text=text, latency_s=0.0, eval_count=len(text.split()))
