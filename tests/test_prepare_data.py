import pytest

from eval.prepare_data import make_records, parse_gold_answer, sample_indices, write_frozen


@pytest.mark.parametrize(
    "answer, expected",
    [
        ("Natalia sold 48/2 = <<48/2=24>>24 clips in May.\n#### 72", "72"),
        ("Total is 1,000 + 250 = <<1000+250=1250>>1250\n#### 1,250", "1250"),
        ("Big number\n#### 1,450,000", "1450000"),
        ("The temperature dropped below zero.\n#### -10", "-10"),
        ("Trailing whitespace\n####   18  \n", "18"),
    ],
)
def test_parse_gold_answer(answer, expected):
    assert parse_gold_answer(answer) == expected


@pytest.mark.parametrize(
    "answer",
    [
        "no marker at all",
        "#### 1\n#### 2",  # ambiguous: two markers
        "#### 12.5",  # GSM8K gold answers are all integers; anything else means a parsing problem
        "#### ",
    ],
)
def test_parse_gold_answer_rejects_malformed(answer):
    with pytest.raises(ValueError):
        parse_gold_answer(answer)


def test_sample_indices_is_deterministic_sorted_and_unique():
    first = sample_indices(n_total=1319, n=100, seed=42)
    assert first == sample_indices(n_total=1319, n=100, seed=42)
    assert first == sorted(first)
    assert len(set(first)) == 100
    assert all(0 <= i < 1319 for i in first)
    assert first != sample_indices(n_total=1319, n=100, seed=43)


def test_make_records_keeps_original_index_in_id():
    rows = [
        {"question": "q0", "answer": "#### 1"},
        {"question": "q1", "answer": "#### 2,000"},
        {"question": "q2", "answer": "#### -3"},
    ]
    records = make_records(rows, indices=[0, 2], split="test")
    assert records == [
        {"id": "gsm-test-0000", "question": "q0", "answer": "1"},
        {"id": "gsm-test-0002", "question": "q2", "answer": "-3"},
    ]


def test_write_frozen_never_overwrites_different_content(tmp_path):
    path = tmp_path / "data" / "test.jsonl"
    assert write_frozen(path, "a\n") == "written"
    assert write_frozen(path, "a\n") == "unchanged"
    with pytest.raises(RuntimeError, match="refusing to overwrite"):
        write_frozen(path, "b\n")
    assert path.read_text(encoding="utf-8") == "a\n"
