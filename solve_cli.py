"""Ask one maths question and watch both models solve it, debating if they disagree.

Usage:
    python solve_cli.py "Tom has 3 apples and buys 4 more. How many?"
    python solve_cli.py            # prompts for the question
    python solve_cli.py --sequential --show-text "..."
"""

import argparse

from orchestrator.client import OllamaClient
from orchestrator.debate import Outcome, orchestrate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="?", help="the question (prompted for if omitted)")
    parser.add_argument("--sequential", action="store_true", help="call the models one after the other")
    parser.add_argument("--show-text", action="store_true", help="print each model's full reply")
    return parser.parse_args()


def print_outcome(outcome: Outcome, show_text: bool) -> None:
    for attempt in outcome.attempts:
        label = "solve" if attempt.round == 0 else f"debate round {attempt.round}"
        print(
            f"[{label}] {attempt.model:12} answer={attempt.answer!s:>10} "
            f"({attempt.extract_method}, {attempt.latency_s:.1f}s incl. {attempt.load_s:.1f}s load, "
            f"{attempt.tokens} tokens)"
        )
        if show_text:
            print("    " + attempt.text.strip().replace("\n", "\n    ") + "\n")
    how = f"agreed after {outcome.rounds_used} debate round(s)" if outcome.agreed else "no agreement, fallback model decided"
    print(f"\nFinal answer: {outcome.final_answer}  ({how}; {outcome.latency_s:.1f}s total)")


def main() -> None:
    args = parse_args()
    question = args.question or input("Maths question:\n> ")
    outcome = orchestrate(OllamaClient(), question, parallel=not args.sequential)
    print_outcome(outcome, args.show_text)


if __name__ == "__main__":
    main()
