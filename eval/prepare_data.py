"""Build the frozen GSM8K dev and test sets.

Downloads the official GSM8K files from openai/grade-school-math (MIT licence) at a pinned commit,
checks their SHA-256, and samples:
  - 100 questions from the test split  -> eval/data/test.jsonl
  - 20 questions from the train split  -> eval/data/dev.jsonl (the only set prompts are tuned on)

Output is deterministic (fixed commit + checksum + random.Random(42)), so rerunning reproduces the
committed files byte for byte. The script refuses to overwrite an existing file with different content,
so the committed test set cannot change silently.

Usage: python eval/prepare_data.py
"""

import hashlib
import json
import random
import re
import urllib.request
from pathlib import Path
from typing import Any

COMMIT = "3101c7d5072418e28b9008a6636bde82a006892c"
URL = "https://raw.githubusercontent.com/openai/grade-school-math/{commit}/grade_school_math/data/{split}.jsonl"
EXPECTED_SHA256 = {
    "test": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
    "train": "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
}
SEED = 42
# (source split, output name, sample size)
SETS = [("test", "test", 100), ("train", "dev", 20)]
DATA_DIR = Path(__file__).resolve().parent / "data"

_INTEGER = re.compile(r"-?\d+")


def parse_gold_answer(answer: str) -> str:
    """Return the gold number after GSM8K's '####' marker, commas removed, e.g. '#### 1,250' -> '1250'.

    Strict on purpose: every GSM8K gold answer is a single integer, so anything else is a data error
    and should fail loudly rather than produce a wrong label.
    """
    parts = answer.split("####")
    if len(parts) != 2:
        raise ValueError(f"expected exactly one '####' marker, found {len(parts) - 1}")
    value = parts[1].strip().replace(",", "")
    if not _INTEGER.fullmatch(value):
        raise ValueError(f"gold answer is not an integer: {parts[1].strip()!r}")
    return value


def sample_indices(n_total: int, n: int, seed: int) -> list[int]:
    """Sample n distinct row indices with a private RNG (no global random state); sorted for readability."""
    return sorted(random.Random(seed).sample(range(n_total), n))


def make_records(rows: list[dict[str, Any]], indices: list[int], split: str) -> list[dict[str, str]]:
    """One record per sampled row; the id keeps the original GSM8K index so any question can be traced."""
    return [
        {"id": f"gsm-{split}-{i:04d}", "question": rows[i]["question"], "answer": parse_gold_answer(rows[i]["answer"])}
        for i in indices
    ]


def download_split(split: str) -> list[dict[str, Any]]:
    """Fetch a split at the pinned commit and verify its checksum before parsing."""
    with urllib.request.urlopen(URL.format(commit=COMMIT, split=split), timeout=60) as response:
        raw = response.read()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != EXPECTED_SHA256[split]:
        raise RuntimeError(f"{split}.jsonl checksum mismatch: got {digest}")
    return [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]


def to_jsonl(records: list[dict[str, str]]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)


def write_frozen(path: Path, content: str) -> str:
    """Write content, but never replace an existing file that differs. Returns what happened."""
    if path.exists():
        if path.read_text(encoding="utf-8") == content:
            return "unchanged"
        raise RuntimeError(f"{path} exists with different content; refusing to overwrite a frozen set")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")
    return "written"


def main() -> None:
    for split, name, n in SETS:
        rows = download_split(split)
        records = make_records(rows, sample_indices(len(rows), n, SEED), split)
        path = DATA_DIR / f"{name}.jsonl"
        status = write_frozen(path, to_jsonl(records))
        print(f"{name}: {len(records)} questions from GSM8K {split} ({len(rows)} rows) -> {path} [{status}]")


if __name__ == "__main__":
    main()
