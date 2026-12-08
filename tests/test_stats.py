import pytest

from orchestrator.stats import mcnemar_exact_p, p95, wilson_interval


@pytest.mark.parametrize(
    "k, n, low, high",
    [
        (8, 10, 0.4902, 0.9433),
        (0, 10, 0.0, 0.2775),
        (10, 10, 0.7225, 1.0),
        (50, 100, 0.4038, 0.5962),
    ],
)
def test_wilson_interval_known_values(k, n, low, high):
    lo, hi = wilson_interval(k, n)
    assert lo == pytest.approx(low, abs=1e-4)
    assert hi == pytest.approx(high, abs=1e-4)


def test_wilson_interval_empty():
    assert wilson_interval(0, 0) == (0.0, 0.0)


@pytest.mark.parametrize(
    "b, c, p",
    [
        (0, 0, 1.0),  # no discordant pairs: no evidence of a difference
        (0, 6, 0.03125),  # 2 * 0.5**6
        (6, 0, 0.03125),  # symmetric
        (1, 1, 1.0),  # capped at 1
        (2, 8, 0.109375),  # 2 * (1 + 10 + 45) / 1024
    ],
)
def test_mcnemar_exact_p(b, c, p):
    assert mcnemar_exact_p(b, c) == pytest.approx(p)


def test_p95_nearest_rank():
    assert p95([]) is None
    assert p95([5.0]) == 5.0
    assert p95(list(range(1, 101))) == 95
    assert p95(list(range(1, 21))) == 19  # ceil(0.95 * 20) = 19th smallest
