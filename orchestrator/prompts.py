"""Prompt templates. Any change here must bump PROMPT_VERSION in config.py."""

FINAL_ANSWER_RULE = (
    "Solve the problem step by step. "
    "Then end your reply with exactly one line in the form:\n"
    "Final answer: <number>\n"
    "Write only the number on that line: no units, no words."
)


DEBATE_INSTRUCTION = (
    "Two solutions to the problem below reach different final answers. "
    "Check both solutions step by step and find the error in whichever one is wrong; it may be your own. "
    "Then solve the problem correctly."
)


def debate_messages(question: str, own: str, other: str) -> list[dict[str, str]]:
    """Messages for a debate round: the model re-checks its own previous solution against the other one.

    Deliberately neutral: it never says which solution is right or that the other is "probably correct",
    because small models then agree blindly instead of checking the arithmetic.
    """
    content = (
        f"{DEBATE_INSTRUCTION}\n\n"
        f"Problem:\n{question}\n\n"
        f"Your previous solution:\n{own}\n\n"
        f"Another solution:\n{other}"
    )
    return [
        {"role": "system", "content": FINAL_ANSWER_RULE},
        {"role": "user", "content": content},
    ]


def solve_messages(question: str) -> list[dict[str, str]]:
    """Messages for a model's first, independent attempt at a question."""
    return [
        {"role": "system", "content": FINAL_ANSWER_RULE},
        {"role": "user", "content": question},
    ]
