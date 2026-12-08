"""Two-model solve-then-debate orchestration.

    question -> A and B solve independently (round 0)
             -> same number?  yes -> done (agreement, round 0)
             -> no: round r = 1..max_rounds: each model sees its own previous solution and the other's,
                    re-checks both and answers again; stop as soon as they agree
             -> still disagree -> the fallback model's last answer

Rounds are symmetric: both models answer round r from the round r-1 solutions, so neither gets the last word.
"""

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from typing import Callable, Literal

from orchestrator.client import LLMClient
from orchestrator.config import FALLBACK_MODEL, MAX_DEBATE_ROUNDS, MODEL_A, MODEL_B
from orchestrator.extract import answers_equal
from orchestrator.prompts import debate_messages
from orchestrator.solve import Attempt, run_attempt, solve


@dataclass(frozen=True)
class Outcome:
    final_answer: str | None
    agreed: bool
    rounds_used: int
    decided_by: Literal["agreement", "fallback"]
    attempts: list[Attempt]  # every call, in order: (A, B) for round 0, then (A, B) per debate round
    latency_s: float  # wall-clock for the whole question; this is what parallelism can reduce


def _run_pair(
    first: Callable[[], Attempt], second: Callable[[], Attempt], parallel: bool
) -> tuple[Attempt, Attempt]:
    """Run two model calls, concurrently or one after the other.

    Threads (not processes) are enough: each call just waits on HTTP while Ollama does the work. Whether this
    is actually faster depends on the server: on a CPU-only machine both models compete for the same cores.
    """
    if not parallel:
        return first(), second()
    with ThreadPoolExecutor(max_workers=2) as pool:
        future_first, future_second = pool.submit(first), pool.submit(second)
        return future_first.result(), future_second.result()


def _debate_turn(client: LLMClient, model: str, question: str, own: Attempt, other: Attempt, round_: int) -> Attempt:
    return run_attempt(client, model, debate_messages(question, own=own.text, other=other.text), round_)


def orchestrate(
    client: LLMClient,
    question: str,
    *,
    model_a: str = MODEL_A,
    model_b: str = MODEL_B,
    fallback_model: str = FALLBACK_MODEL,
    max_rounds: int = MAX_DEBATE_ROUNDS,
    parallel: bool = True,
) -> Outcome:
    if fallback_model not in (model_a, model_b):
        raise ValueError(f"fallback_model {fallback_model!r} must be {model_a!r} or {model_b!r}")

    start = time.perf_counter()
    a, b = _run_pair(partial(solve, client, model_a, question), partial(solve, client, model_b, question), parallel)
    attempts = [a, b]

    rounds_used = 0
    # answers_equal(None, ...) is False, so an unparseable answer counts as a disagreement and triggers debate.
    while not answers_equal(a.answer, b.answer) and rounds_used < max_rounds:
        rounds_used += 1
        a, b = _run_pair(
            partial(_debate_turn, client, model_a, question, a, b, rounds_used),
            partial(_debate_turn, client, model_b, question, b, a, rounds_used),
            parallel,
        )
        attempts += [a, b]

    if answers_equal(a.answer, b.answer):
        final_answer, agreed, decided_by = a.answer, True, "agreement"
    else:
        final_answer = (a if fallback_model == model_a else b).answer
        agreed, decided_by = False, "fallback"

    return Outcome(
        final_answer=final_answer,
        agreed=agreed,
        rounds_used=rounds_used,
        decided_by=decided_by,
        attempts=attempts,
        latency_s=time.perf_counter() - start,
    )
