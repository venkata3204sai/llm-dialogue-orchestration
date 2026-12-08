import pytest

from orchestrator.extract import Extracted, answers_equal, extract_answer
from orchestrator.prompts import solve_messages


@pytest.mark.parametrize(
    "text, value",
    [
        ("She has 3 + 4 = 7.\nFinal answer: 7", "7"),
        ("Final answer: $1,250", "1250"),
        ("Final answer: 1,250.00", "1250.00"),
        ("Final answer: -3", "-3"),
        ("Final answer: 0.5", "0.5"),
        ("Final answer: .5", ".5"),
        ("Final answer: 25%", "25"),
        ("Final answer: 12 apples", "12"),
        ("Final answer: 18.", "18"),
        ("**Final Answer:** 18", "18"),
        ("**Final answer**: 18", "18"),
        ("final answer is 18", "18"),
        ("Final answer: \\boxed{18}", "18"),
        ("Final answer: 12,000,000", "12000000"),
        # two final-answer lines: the last one wins
        ("Final answer: 5\nWait, I made an error.\nFinal answer: 7", "7"),
        # number on the line after the marker
        ("Reasoning 3 * 4 = 12.\nFinal answer:\n\n42", "42"),
        # <think> blocks are stripped before anything else
        ("<think>Maybe Final answer: 99</think>\nFinal answer: 4", "4"),
    ],
)
def test_extract_from_final_answer_line(text, value):
    assert extract_answer(text) == Extracted(value=value, method="final_line")


@pytest.mark.parametrize(
    "text, value",
    [
        ("So she has 3 + 4 = 7 apples.", "7"),
        ("<think>Final answer: 99</think>\nShe pays 10 dollars.", "10"),
        ("Step-2 gives 5", "5"),  # hyphen glued to a word is not a minus sign
        ("10-3 leaves 7 marbles", "7"),
        ("A loss of -15 dollars.", "-15"),
        ("He paid $1,250.50 in total.", "1250.50"),
        ("Born in 1,2345 cases", "2345"),  # malformed thousands grouping is not one number
        # mentioning "final answer" in prose is not an answer line
        ("Let me find the final answer. 3+4=7", "7"),
    ],
)
def test_extract_falls_back_to_last_number(text, value):
    assert extract_answer(text) == Extracted(value=value, method="last_number")


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   \n ",
        "I cannot solve this.",
        # a number in the reasoning but none on the answer line: do NOT grade the reasoning number
        "The total is 42.\nFinal answer: unknown",
        "<think>The answer is 12</think>",
    ],
)
def test_extract_returns_none(text):
    assert extract_answer(text) == Extracted(value=None, method="none")


@pytest.mark.parametrize(
    "a, b, equal",
    [
        ("12", "12", True),
        ("12", "12.0", True),
        ("12.00", "12", True),
        ("1250.00", "1250", True),
        ("-3", "-3.0", True),
        (".5", "0.5", True),
        ("12", "13", False),
        ("-3", "3", False),
        (None, "12", False),
        (None, None, False),  # two unparseable answers do not "agree"
        ("abc", "12", False),
    ],
)
def test_answers_equal(a, b, equal):
    assert answers_equal(a, b) is equal


def test_solve_messages_ask_for_final_answer_line():
    messages = solve_messages("Tom has 3 apples and buys 2 more. How many?")
    assert messages[-1]["role"] == "user"
    assert "Tom has 3 apples" in messages[-1]["content"]
    assert "Final answer:" in "".join(m["content"] for m in messages)
