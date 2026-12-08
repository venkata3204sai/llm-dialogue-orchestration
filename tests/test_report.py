import pytest

from orchestrator.report import compute_summary, render_summary

A, B = "model-a", "model-b"
META = {
    "type": "meta",
    "set": "dev",
    "config": {
        "models": {"A": {"name": A}, "B": {"name": B}},
        "fallback_model": A,
        "parallel": False,
        "prompt_version": "v0",
        "seed": 42,
        "temperature": 0,
    },
}


def att(model, round_, correct, method="final_line", latency=5.0, load=1.0, answer=None):
    return {
        "model": model, "round": round_, "correct": correct, "extract_method": method,
        "latency_s": latency, "load_s": load, "answer": answer if answer is not None else ("1" if correct else "0"),
    }


def rec(qid, correct, agreed, rounds, decided_by, attempts):
    return {
        "type": "question", "id": qid, "correct": correct, "agreed": agreed, "rounds_used": rounds,
        "decided_by": decided_by, "attempts": attempts, "parallel": False,
        "latency_s": 99.0, "latency_excl_load_s": 4.0 * len(attempts),
    }


# Five questions, each covering one case:
RECORDS = [
    # q1: both right at round 0
    rec("q1", True, True, 0, "agreement", [att(A, 0, True), att(B, 0, True)]),
    # q2: both agree on the same wrong number at round 0
    rec("q2", False, True, 0, "agreement", [att(A, 0, False, answer="5"), att(B, 0, False, answer="5")]),
    # q3: A (fallback) wrong, B right; debate converges on the right answer -> FIXED
    rec("q3", True, True, 1, "agreement", [att(A, 0, False), att(B, 0, True), att(A, 1, True), att(B, 1, True)]),
    # q4: A right, B wrong; debate converges on the wrong answer -> BROKE
    rec("q4", False, True, 1, "agreement", [att(A, 0, True), att(B, 0, False), att(A, 1, False), att(B, 1, False)]),
    # q5: never agree; fallback A decides (A right throughout). B needed the extraction fallback.
    rec("q5", True, False, 2, "fallback", [
        att(A, 0, True), att(B, 0, False, method="last_number"),
        att(A, 1, True), att(B, 1, False, method="none"),
        att(A, 2, True), att(B, 2, False),
    ]),
]


@pytest.fixture
def summary():
    return compute_summary(META, RECORDS)


def test_accuracies(summary):
    assert summary["n"] == 5
    assert summary["accuracy"]["A"] == (3, 5)  # q1, q4, q5
    assert summary["accuracy"]["B"] == (2, 5)  # q1, q3
    assert summary["accuracy"]["system"] == (3, 5)  # q1, q3, q5
    assert summary["accuracy"]["oracle"] == (4, 5)  # everything except q2


def test_agreement_only(summary):
    # agreed at round 0 on q1 and q2; right on q1 only
    assert summary["agreement_only"] == {"correct": 1, "covered": 2, "n": 5}


def test_debate_analysis(summary):
    d = summary["debate"]
    assert d["disagreements"] == 3  # q3, q4, q5
    assert (d["fixed"], d["broke"]) == (1, 1)  # q3 fixed, q4 broke (relative to fallback A's round-0 answer)
    assert d["vs_model"] == {"A": {"fixed": 1, "broke": 1}, "B": {"fixed": 1, "broke": 0}}  # vs B: q5 fixed
    assert d["agreed_but_wrong"] == 2  # q2 (round 0) and q4 (after debate)
    assert d["agreed_but_wrong_round0"] == 1
    assert d["rounds_used"] == {0: 2, 1: 2, 2: 1}
    assert d["fallback_decided"] == {"count": 1, "correct": 1}


def test_mcnemar_against_best_single_model(summary):
    m = summary["mcnemar"]
    assert m["baseline"] == "A"  # A is the more accurate single model
    # system right & A wrong: q3; system wrong & A right: q4
    assert (m["system_only"], m["baseline_only"]) == (1, 1)
    assert m["p_value"] == pytest.approx(1.0)


def test_format_following(summary):
    f = summary["format"]
    assert f["A"] == {"attempts": 9, "final_line": 9, "last_number": 0, "none": 0, "hit_cap": 0}
    assert f["B"] == {"attempts": 9, "final_line": 7, "last_number": 1, "none": 1, "hit_cap": 0}


def test_latency_excludes_load(summary):
    lat = summary["latency"]
    assert lat["A"]["mean"] == pytest.approx(4.0)  # 5.0 - 1.0 load on every round-0 attempt
    assert lat["system"]["mean"] == pytest.approx(4.0 * (2 + 2 + 4 + 4 + 6) / 5)


def test_render_contains_table_and_honest_significance_note(summary):
    text = render_summary(META, summary)
    assert "| Model A alone (model-a) |" in text
    assert "| Full system |" in text
    assert "not significant" in text
    assert "60.0% (3/5)" in text
    assert text.isascii()  # renders correctly in any Windows console


def test_replies_cut_off_by_the_token_cap_are_counted_and_shown():
    cut = {**att(A, 0, False, method="last_number"), "truncated": True}
    records = [rec("q1", False, True, 0, "agreement", [cut, att(B, 0, False)])]
    s = compute_summary(META, records)

    assert s["format"]["A"]["hit_cap"] == 1
    assert s["format"]["B"]["hit_cap"] == 0  # records written before the cap existed have no flag: counted as 0
    assert "Hit token cap" in render_summary(META, s)
