"""Small-sample statistics for the evaluation (standard library only)."""

import math


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion k/n.

    Preferred over the textbook p ± z*sqrt(p(1-p)/n) because that one collapses to zero width at 0% or 100%
    and can leave [0, 1]; Wilson stays sensible for n = 20 or 100 and extreme accuracies.
    """
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact_p(b: int, c: int) -> float:
    """Two-sided exact McNemar test for paired right/wrong outcomes.

    b = questions only system X got right, c = questions only system Y got right. Questions both got right
    (or both wrong) carry no information about which is better, so only the b + c discordant ones count.
    Under H0 each discordant question is a fair coin flip, so b ~ Binomial(b + c, 0.5). Exact rather than the
    chi-squared approximation, because with n = 100 the discordant count is often well under 25.
    """
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def p95(values: list[float]) -> float | None:
    """95th percentile by nearest rank (an observed value, no interpolation)."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]
