"""One model call -> one graded-ready Attempt."""

from dataclasses import dataclass

from orchestrator.client import LLMClient
from orchestrator.config import MODEL_OPTIONS
from orchestrator.extract import Method, extract_answer
from orchestrator.prompts import solve_messages


@dataclass(frozen=True)
class Attempt:
    model: str
    round: int  # 0 = independent solve, 1..N = debate rounds
    text: str
    answer: str | None
    extract_method: Method
    latency_s: float  # wall-clock, including load_s
    tokens: int | None
    load_s: float  # model loading time inside latency_s (models are unloaded after every call)
    truncated: bool = False  # cut off by the token cap (config.MAX_TOKENS)


def run_attempt(client: LLMClient, model: str, messages: list[dict[str, str]], round_: int) -> Attempt:
    """Call the model with the fixed deterministic options and extract its answer."""
    result = client.chat(model, messages, MODEL_OPTIONS)
    extracted = extract_answer(result.text)
    return Attempt(
        model=model,
        round=round_,
        text=result.text,
        answer=extracted.value,
        extract_method=extracted.method,
        latency_s=result.latency_s,
        tokens=result.eval_count,
        load_s=result.load_s,
        truncated=result.truncated,
    )


def solve(client: LLMClient, model: str, question: str) -> Attempt:
    """A model's independent first attempt (round 0). At temperature 0 this is also its 'alone' baseline."""
    return run_attempt(client, model, solve_messages(question), round_=0)
