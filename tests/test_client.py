from types import SimpleNamespace

import pytest

from orchestrator import config
from orchestrator.client import ChatResult, OllamaClient
from tests.fakes import FakeClient

MESSAGES = [{"role": "user", "content": "What is 2+3?"}]


def test_model_options_are_deterministic_and_capped():
    # num_predict caps reply length: on the test set Llama once looped for ~20,000 tokens without it.
    assert config.MODEL_OPTIONS == {"temperature": 0, "seed": 42, "num_predict": 2048}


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
        return SimpleNamespace(
            message=SimpleNamespace(content="Final answer: 5"), eval_count=7, load_duration=2_500_000_000,
            done_reason="stop",
        )

    client = OllamaClient(host="http://unused:1")
    monkeypatch.setattr(client._client, "chat", fake_chat)

    result = client.chat("qwen2.5:3b", MESSAGES, config.MODEL_OPTIONS)

    assert isinstance(result, ChatResult)
    assert result.text == "Final answer: 5"
    assert result.eval_count == 7
    assert result.latency_s >= 0
    assert result.load_s == 2.5
    assert result.truncated is False
    assert seen == {
        "model": "qwen2.5:3b",
        "messages": MESSAGES,
        "options": config.MODEL_OPTIONS,
        "stream": False,
        "keep_alive": 0,  # unload after every call: see config.KEEP_ALIVE
    }


def test_describe_returns_name_digest_and_short_id(monkeypatch):
    client = OllamaClient(host="http://unused:1")
    details = SimpleNamespace(parameter_size="3.2B", quantization_level="Q4_K_M")
    listing = SimpleNamespace(models=[
        SimpleNamespace(model="other:1b", digest="f" * 64, size=1, details=details),
        SimpleNamespace(model="qwen2.5:3b", digest="357c53fb659c" + "0" * 52, size=1_900_000_000, details=details),
    ])
    monkeypatch.setattr(client._client, "list", lambda: listing)

    info = client.describe("qwen2.5:3b")
    assert info == {
        "name": "qwen2.5:3b", "id": "357c53fb659c", "digest": "357c53fb659c" + "0" * 52,
        "size_bytes": 1_900_000_000, "parameter_size": "3.2B", "quantization": "Q4_K_M",
    }
    with pytest.raises(LookupError):
        client.describe("missing:7b")


def test_ollama_client_handles_missing_load_duration(monkeypatch):
    client = OllamaClient(host="http://unused:1")
    monkeypatch.setattr(
        client._client,
        "chat",
        lambda **_: SimpleNamespace(message=SimpleNamespace(content=""), eval_count=None, load_duration=None),
    )
    assert client.chat("m", MESSAGES, {}).load_s == 0.0


def test_ollama_client_flags_replies_cut_off_by_the_token_cap(monkeypatch):
    client = OllamaClient(host="http://unused:1")
    monkeypatch.setattr(client._client, "chat", lambda **kw: SimpleNamespace(
        message=SimpleNamespace(content="1 2 3"), eval_count=2048, load_duration=0, done_reason="length"))

    assert client.chat("llama3.2:3b", MESSAGES, config.MODEL_OPTIONS).truncated is True


def test_run_attempt_records_truncation():
    from orchestrator.solve import run_attempt

    class CutOff:
        def chat(self, model, messages, options):
            return ChatResult(text="loop loop 7", latency_s=1.0, eval_count=2048, truncated=True)

    attempt = run_attempt(CutOff(), "llama3.2:3b", MESSAGES, round_=0)
    assert attempt.truncated is True
    assert attempt.answer == "7"  # still scored on what it wrote; the report counts cut-off replies separately
