"""Turn a model's free-text reply into one number.

Every accuracy figure depends on this module, so it is deliberately conservative:

1. Strip <think>...</think> blocks (reasoning-model scratchpads that may contain abandoned answers).
2. If there is a "Final answer:" marker, use the LAST one (models sometimes correct themselves) and take the
   first number on that line, or on the next non-empty line if the marker ends its line.
   If that line has no number, return None: falling back to a number from the reasoning would grade an
   intermediate result as the answer and inflate accuracy.
3. Only with no marker at all: take the last number in the text (method "last_number"). The eval reports how
   often this was needed, as a format-following metric.
4. Otherwise None.
"""

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Literal

Method = Literal["final_line", "last_number", "none"]

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

# "Final answer:", "final answer is", "**Final answer**:", ... A bare mention in prose ("let me find the
# final answer.") does not count: it must be followed by ':', '=' or 'is'.
_MARKER = re.compile(r"final\s+answer\s*\**\s*(?::|=|\bis\b)", re.IGNORECASE)

# A number: optional minus, then either correctly grouped thousands (1,250 / 12,000,000) or plain digits,
# then optional decimals; or a bare decimal like .5.
# The lookbehind (?<![\w.]) stops "Step-2" or "10-3" from yielding a negative number, and stops matching
# in the middle of a token. "$" and "%" are simply not part of the match.
_NUMBER = re.compile(
    r"(?<![\w.])-?(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.\d+)?"
    r"|(?<![\w.])-?\.\d+"
)


@dataclass(frozen=True)
class Extracted:
    value: str | None  # normalised number string (commas removed), e.g. "1250.00"
    method: Method


def _normalise(number: str) -> str:
    return number.replace(",", "")


def _first_number(text: str) -> str | None:
    match = _NUMBER.search(text)
    return _normalise(match.group()) if match else None


def _answer_after_marker(text: str, marker_end: int) -> str | None:
    """First number on the rest of the marker's line, or on the next non-empty line if the rest is blank."""
    rest_of_line, _, after = text[marker_end:].partition("\n")
    number = _first_number(rest_of_line)
    if number is not None or rest_of_line.strip(" \t*:") != "":
        return number
    for line in after.splitlines():
        if line.strip():
            return _first_number(line)
    return None


def extract_answer(text: str) -> Extracted:
    cleaned = _THINK.sub("", text)

    markers = list(_MARKER.finditer(cleaned))
    if markers:
        value = _answer_after_marker(cleaned, markers[-1].end())
        return Extracted(value, "final_line") if value is not None else Extracted(None, "none")

    numbers = _NUMBER.findall(cleaned)
    if numbers:
        return Extracted(_normalise(numbers[-1]), "last_number")
    return Extracted(None, "none")


def answers_equal(a: str | None, b: str | None) -> bool:
    """Numeric equality via Decimal, so "12" == "12.0" == "12.00". Missing or unparseable never matches.

    Decimal rather than float: exact for the decimal strings models write, with no 0.1 + 0.2 surprises.
    """
    if a is None or b is None:
        return False
    try:
        return Decimal(a) == Decimal(b)
    except InvalidOperation:
        return False
