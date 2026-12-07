"""Run the orchestration over a question set and store one graded record per question.

Results file (jsonl): line 1 is a "meta" record (models, prompt version, seed, git commit, data checksum, ...);
every following line is one "question" record with all attempts. At temperature 0 the round-0 attempts ARE
the single-model baselines, so "A alone" and "B alone" cost no extra calls.

Resumable: each record is appended and flushed as soon as the question finishes. On restart, finished ids are
skipped, but only if the stored meta config equals the current one, so a run can never mix two setups.
"""

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

from orchestrator.client import LLMClient
from orchestrator.debate import Outcome, orchestrate
from orchestrator.extract import answers_equal

Record = dict[str, Any]
Progress = Callable[[Record, int, int], None]


class ConfigMismatch(RuntimeError):
    """An existing partial results file was produced with a different configuration."""


def pair_latency(attempts: list[dict[str, Any]], parallel: bool, max_round: int | None = None) -> float:
    """Model-compute latency of the system for one question, excluding model-load time.

    Parallel: within a round both models run at once, so the round costs the slower call. Sequential: the sum.
    Load time is excluded because models are unloaded after every call only for reproducibility; a deployed
    system would keep them in memory.
    """
    by_round: dict[int, list[float]] = {}
    for a in attempts:
        if max_round is None or a["round"] <= max_round:
            by_round.setdefault(a["round"], []).append(a["latency_s"] - a["load_s"])
    return sum((max(costs) if parallel else sum(costs)) for costs in by_round.values())


def question_record(row: dict[str, str], outcome: Outcome, parallel: bool) -> Record:
    gold = row["answer"]
    attempts = [{**asdict(a), "correct": answers_equal(a.answer, gold)} for a in outcome.attempts]
    return {
        "type": "question",
        "id": row["id"],
        "gold": gold,
        "final_answer": outcome.final_answer,
        "correct": answers_equal(outcome.final_answer, gold),
        "agreed": outcome.agreed,
        "rounds_used": outcome.rounds_used,
        "decided_by": outcome.decided_by,
        "parallel": parallel,
        "latency_s": outcome.latency_s,  # measured wall-clock, including model loads
        "load_s": sum(a.load_s for a in outcome.attempts),
        "latency_excl_load_s": pair_latency(attempts, parallel),
        "attempts": attempts,
    }


def load_results(path: Path) -> tuple[Record | None, list[Record]]:
    """Read (meta, question records). A truncated final line (crash mid-write) is ignored."""
    if not path.exists():
        return None, []
    meta, records = None, []
    lines = path.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                break  # half-written last line: that question will simply be redone
            raise
        if item.get("type") == "meta":
            meta = item
        else:
            records.append(item)
    return meta, records


def _rewrite(path: Path, meta: Record, records: list[Record]) -> None:
    """Rewrite the file without a truncated tail, so appends continue on a clean line."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in [meta, *records]), encoding="utf-8")
    os.replace(tmp, path)


def _append(path: Path, record: Record) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())  # survive a sleep/crash right after this question


def run_questions(
    client: LLMClient,
    rows: list[dict[str, str]],
    path: Path,
    meta: Record,
    *,
    model_a: str,
    model_b: str,
    fallback_model: str,
    max_rounds: int,
    parallel: bool,
    on_progress: Progress | None = None,
) -> list[Record]:
    """Evaluate every row not already in `path`; return all records in file order."""
    stored_meta, records = load_results(path)
    if stored_meta is not None and stored_meta.get("config") != meta.get("config"):
        raise ConfigMismatch(f"{path} was started with a different configuration; refusing to resume")
    path.parent.mkdir(parents=True, exist_ok=True)
    _rewrite(path, stored_meta or meta, records)

    done = {r["id"] for r in records}
    for row in rows:
        if row["id"] in done:
            continue
        outcome = orchestrate(
            client, row["question"], model_a=model_a, model_b=model_b,
            fallback_model=fallback_model, max_rounds=max_rounds, parallel=parallel,
        )
        record = question_record(row, outcome, parallel)
        _append(path, record)
        records.append(record)
        if on_progress:
            on_progress(record, len(records), len(rows))
    return records
