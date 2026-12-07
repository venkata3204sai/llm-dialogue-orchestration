from types import SimpleNamespace

import pytest

from orchestrator import config
from orchestrator.client import ChatResult, OllamaClient
from tests.fakes import FakeClient

MESSAGES = [{"role": "user", "content": "What is 2+3?"}]


def test_model_options_are_deterministic():
    assert config.MODEL_OPTIONS == {"temperature": 0, "seed": 42}


def test_fake_client_returns_replies_in_order_per_model():
    fake = FakeClient({"a": ["first", "second"], "b": ["other"]})

    assert fake.chat("a", MESSAGES, config.MODEL_OPTIONS).text == "first"
    assert fake.chat("b", MESSAGES, config.MODEL_OPTIONS).text == "other"
    assert fake.chat("a", MESSAGES, config.MODEL_OPTIONS).text == "second"
    assert [c.model for c in fake.calls] == ["a", "b", "a"]
    assert fake.calls[0].messages == MESSAGES
    assert fake.calls[0].options == config.MODEL_OPTIONS


def test_fake_client_raises_when_replies_run_out():
    fake = FakeClient({"a": ["only one"]})
    fake.chat("a", MESSAGES, {})

    with pytest.raises(AssertionError, match="no scripted reply"):
        fake.chat("a", MESSAGES, {})
    with pytest.raises(AssertionError, match="no scripted reply"):
        fake.chat("unknown", MESSAGES, {})


def test_ollama_client_maps_response_and_passes_arguments(monkeypatch):
    seen = {}

    def fake_chat(**kwargs):
        seen.update(kwargs)
        return SimpleNamespace(message=SimpleNamespace(content="Final answer: 5"), eval_count=7)

    client = OllamaClient(host="http://unused:1")
    monkeypatch.setattr(client._client, "chat", fake_chat)

    result = client.chat("qwen2.5:3b", MESSAGES, config.MODEL_OPTIONS)

    assert isinstance(result, ChatResult)
    assert result.text == "Final answer: 5"
    assert result.eval_count == 7
    assert result.latency_s >= 0
    assert seen == {
        "model": "qwen2.5:3b",
        "messages": MESSAGES,
        "options": config.MODEL_OPTIONS,
        "stream": False,
    }
