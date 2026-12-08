import pytest

from orchestrator.debate import orchestrate
from orchestrator.prompts import debate_messages
from orchestrator.solve import solve
from tests.fakes import FakeClient

Q = "Tom has 3 apples and buys 4 more. How many apples does he have?"
A, B = "model-a", "model-b"


def run(replies, *, fallback=A, max_rounds=2, parallel=False):
    client = FakeClient(replies)
    outcome = orchestrate(
        client, Q, model_a=A, model_b=B, fallback_model=fallback, max_rounds=max_rounds, parallel=parallel
    )
    return client, outcome


def test_solve_returns_attempt_with_extracted_answer():
    client = FakeClient({A: ["3 + 4 = 7\nFinal answer: 7"]})
    attempt = solve(client, A, Q)

    assert (attempt.model, attempt.round, attempt.answer, attempt.extract_method) == (A, 0, "7", "final_line")
    assert attempt.text == "3 + 4 = 7\nFinal answer: 7"
    assert attempt.load_s == 0.0
    assert client.calls[0].options == {"temperature": 0, "seed": 42, "num_predict": 2048}
    assert Q in client.calls[0].messages[-1]["content"]


@pytest.mark.parametrize("parallel", [False, True])
def test_agreement_at_round_0_makes_no_debate_calls(parallel):
    client, outcome = run({A: ["Final answer: 7"], B: ["Final answer: 7.0"]}, parallel=parallel)

    assert len(client.calls) == 2
    assert (outcome.final_answer, outcome.agreed, outcome.rounds_used, outcome.decided_by) == (
        "7", True, 0, "agreement"
    )
    assert [(t.model, t.round) for t in outcome.attempts] == [(A, 0), (B, 0)]
    assert outcome.latency_s >= 0


@pytest.mark.parametrize("parallel", [False, True])
def test_disagree_then_agree_at_round_1(parallel):
    client, outcome = run(
        {
            A: ["A0 reasoning\nFinal answer: 12", "I was wrong.\nFinal answer: 7"],
            B: ["B0 reasoning\nFinal answer: 7", "Mine holds.\nFinal answer: 7"],
        },
        parallel=parallel,
    )

    assert len(client.calls) == 4
    assert (outcome.final_answer, outcome.agreed, outcome.rounds_used, outcome.decided_by) == (
        "7", True, 1, "agreement"
    )
    assert [(t.model, t.round, t.answer) for t in outcome.attempts] == [
        (A, 0, "12"), (B, 0, "7"), (A, 1, "7"), (B, 1, "7"),
    ]
    # Each model sees its OWN previous solution and the OTHER's, in the right slots.
    a_round1 = [c for c in client.calls if c.model == A][1]
    b_round1 = [c for c in client.calls if c.model == B][1]
    assert a_round1.messages == debate_messages(Q, own="A0 reasoning\nFinal answer: 12", other="B0 reasoning\nFinal answer: 7")
    assert b_round1.messages == debate_messages(Q, own="B0 reasoning\nFinal answer: 7", other="A0 reasoning\nFinal answer: 12")


@pytest.mark.parametrize("fallback, expected", [(A, "13"), (B, "14")])
def test_never_agree_uses_fallback_models_last_answer(fallback, expected):
    client, outcome = run(
        {
            A: ["Final answer: 11", "Final answer: 12", "Final answer: 13"],
            B: ["Final answer: 21", "Final answer: 22", "Final answer: 14"],
        },
        fallback=fallback,
    )

    assert len(client.calls) == 6  # 2 solves + 2 rounds x 2 models, and no more
    assert (outcome.final_answer, outcome.agreed, outcome.rounds_used, outcome.decided_by) == (
        expected, False, 2, "fallback"
    )


def test_unparseable_answer_counts_as_disagreement():
    client, outcome = run(
        {A: ["I am not sure.", "Final answer: 7"], B: ["Final answer: 7", "Final answer: 7"]}
    )
    assert outcome.rounds_used == 1
    assert outcome.agreed is True
    assert outcome.final_answer == "7"


def test_two_unparseable_answers_do_not_agree():
    client, outcome = run(
        {A: ["no idea", "still no idea", "nope"], B: ["dunno", "dunno", "dunno"]}
    )
    assert outcome.rounds_used == 2
    assert (outcome.agreed, outcome.decided_by, outcome.final_answer) == (False, "fallback", None)


def test_zero_rounds_goes_straight_to_fallback():
    client, outcome = run({A: ["Final answer: 1"], B: ["Final answer: 2"]}, fallback=B, max_rounds=0)
    assert len(client.calls) == 2
    assert (outcome.final_answer, outcome.rounds_used, outcome.decided_by) == ("2", 0, "fallback")


def test_fallback_must_be_one_of_the_two_models():
    with pytest.raises(ValueError):
        orchestrate(FakeClient({}), Q, model_a=A, model_b=B, fallback_model="other")


def test_debate_prompt_is_neutral_and_complete():
    messages = debate_messages(Q, own="MY SOLUTION 12", other="THEIR SOLUTION 7")
    text = "\n".join(m["content"] for m in messages)

    assert Q in text and "MY SOLUTION 12" in text and "THEIR SOLUTION 7" in text
    assert "Final answer:" in text
    # Must not hint which side is right: that causes blind agreement.
    for biased in ("probably", "likely", "more reliable", "defer", "trust", "agree with"):
        assert biased not in text.lower()
