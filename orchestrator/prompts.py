"""Prompt templates. Any change here must bump PROMPT_VERSION in config.py."""

FINAL_ANSWER_RULE = (
    "Solve the problem step by step. "
    "Then end your reply with exactly one line in the form:\n"
    "Final answer: <number>\n"
    "Write only the number on that line: no units, no words."
)


def solve_messages(question: str) -> list[dict[str, str]]:
    """Messages for a model's first, independent attempt at a question."""
    return [
        {"role": "system", "content": FINAL_ANSWER_RULE},
        {"role": "user", "content": question},
    ]
