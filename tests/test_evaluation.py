import json

import pytest

from orchestrator.debate import orchestrate
from orchestrator.evaluation import (
    ConfigMismatch,
    load_results,
    pair_latency,
    question_record,
    run_questions,
)
from tests.fakes import FakeClient

A, B = "model-a", "model-b"
ROWS = [
    {"id": "q1", "question": "Q1?", "answer": "7"},
    {"id": "q2", "question": "Q2?", "answer": "12"},
]
META = {"type": "meta", "config": {"models": [A, B], "prompt_version": "v0"}, "set": "dev"}


def outcome_for(replies, question="Q?", parallel=False):
    client = FakeClient(replies)
    return orchestrate(client, question, model_a=A, model_b=B, fallback_model=A, parallel=parallel)


def test_question_record_grades_system_and_every_attempt():
    outcome = outcome_for({A: ["Final answer: 12", "Final answer: 7"], B: ["Final answer: 7", "Final answer: 7"]})
    record = question_record(ROWS[0], outcome, parallel=False)

    assert record["type"] == "question"
    assert (record["id"], record["gold"], record["final_answer"], record["correct"]) == ("q1", "7", "7", True)
    assert (record["agreed"], record["rounds_used"], record["decided_by"]) == (True, 1, "agreement")
    assert [(a["model"], a["round"], a["answer"], a["correct"]) for a in record["attempts"]] == [
        (A, 0, "12", False), (B, 0, "7", True), (A, 1, "7", True), (B, 1, "7", True),
    ]
    assert record["parallel"] is False
    json.dumps(record)  # must be serialisable as one jsonl line


def test_correct_uses_numeric_equality():
    outcome = outcome_for({A: ["Final answer: 7.00"], B: ["Final answer: 7"]})
    assert question_record(ROWS[0], outcome, parallel=False)["correct"] is True


def _attempt(model, round_, latency, load):
    return {"model": model, "round": round_, "latency_s": latency, "load_s": load}


def test_pair_latency_excludes_load_and_depends_on_mode():
    attempts = [
        _attempt(A, 0, 10.0, 2.0),  # 8 s compute
        _attempt(B, 0, 5.0, 2.0),  # 3 s compute
        _attempt(A, 1, 6.0, 2.0),  # 4 s
        _attempt(B, 1, 9.0, 2.0),  # 7 s
    ]
    assert pair_latency(attempts, parallel=True) == pytest.approx(8 + 7)  # slower of each round
    assert pair_latency(attempts, parallel=False) == pytest.approx(8 + 3 + 4 + 7)  # everything
    assert pair_latency(attempts, parallel=True, max_round=0) == pytest.approx(8)


def make_client():
    return FakeClient({A: ["Final answer: 7", "Final answer: 12"], B: ["Final answer: 7", "Final answer: 12"]})


def run(path, client, rows=ROWS, meta=META):
    return run_questions(
        client, rows, path, meta, model_a=A, model_b=B, fallback_model=A, max_rounds=2, parallel=False
    )


def test_run_questions_writes_meta_then_one_line_per_question(tmp_path):
    path = tmp_path / "run.partial.jsonl"
    records = run(path, make_client())

    assert [r["id"] for r in records] == ["q1", "q2"]
    meta, saved = load_results(path)
    assert meta == META
    assert saved == records


def test_run_questions_resumes_and_skips_done_ids(tmp_path):
    path = tmp_path / "run.partial.jsonl"
    run(path, make_client(), rows=ROWS[:1])

    # Only q2's replies are scripted: calling the models again for q1 would make FakeClient raise.
    resumed_client = FakeClient({A: ["Final answer: 12"], B: ["Final answer: 12"]})
    progress = []
    records = run_questions(
        resumed_client, ROWS, path, META, model_a=A, model_b=B, fallback_model=A, max_rounds=2,
        parallel=False, on_progress=lambda rec, done, total: progress.append((rec["id"], done, total)),
    )

    assert [r["id"] for r in records] == ["q1", "q2"]
    assert len(resumed_client.calls) == 2
    assert progress == [("q2", 2, 2)]
    assert [r["id"] for r in load_results(path)[1]] == ["q1", "q2"]


def test_resume_refuses_different_config(tmp_path):
    path = tmp_path / "run.partial.jsonl"
    run(path, make_client(), rows=ROWS[:1])

    other_meta = {**META, "config": {**META["config"], "prompt_version": "v1"}}
    with pytest.raises(ConfigMismatch):
        run(path, make_client(), meta=other_meta)


def test_resume_tolerates_a_truncated_last_line(tmp_path):
    """If the laptop dies mid-write, the half-written line is dropped and that question is redone."""
    path = tmp_path / "run.partial.jsonl"
    run(path, make_client(), rows=ROWS[:1])
    with path.open("a", encoding="utf-8") as f:
        f.write('{"type": "question", "id": "q2", "gol')

    records = run(path, FakeClient({A: ["Final answer: 12"], B: ["Final answer: 12"]}))
    assert [r["id"] for r in records] == ["q1", "q2"]
    assert [r["id"] for r in load_results(path)[1]] == ["q1", "q2"]
