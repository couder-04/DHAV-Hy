"""Fall-rate statistics for gates (plan file 00, rule S4).

A fall count k out of n runs says little on its own: 0 falls in 12 runs is still consistent with a true fall rate of
22 %. Every gate reports k / n with the exact one-sided 95 % upper bound on the fall rate (Clopper-Pearson), and uses
enough runs that "0 falls" means a low rate.

  upper(k, n)        exact one-sided upper bound on the rate, confidence 1 - alpha
  runs_needed(p)     runs with 0 falls needed to claim rate <= p   (n >= ln(alpha) / ln(1 - p); 59 for 5 %, 149 for 2 %)
  fmt(k, n)          "k/n (<=u %)"

  $PY -m copykit.stats 0 12        ->  0/12 (<=22.1 %)
"""
from __future__ import annotations

import math
import sys


def _binom_cdf(k: int, n: int, p: float) -> float:
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0 if k < n else 1.0
    lp, lq = math.log(p), math.log1p(-p)
    return min(1.0, sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq)
                        for i in range(k + 1)))


def upper(k: int, n: int, alpha: float = 0.05) -> float:
    """Smallest p with P(X <= k | n, p) <= alpha (exact Clopper-Pearson one-sided upper bound)."""
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    if k == 0:
        return 1.0 - alpha ** (1.0 / n)
    lo, hi = k / n, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _binom_cdf(k, n, mid) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def runs_needed(p: float, alpha: float = 0.05) -> int:
    """Runs with zero falls needed for the upper bound to reach p."""
    return math.ceil(math.log(alpha) / math.log1p(-p))


def fmt(k, n, alpha: float = 0.05) -> str:
    if k is None or not n:
        return "-"
    return f"{int(k)}/{int(n)} (<={100 * upper(int(k), int(n), alpha):.1f} %)"


if __name__ == "__main__":
    k, n = int(sys.argv[1]), int(sys.argv[2])
    print(fmt(k, n))
    for p in (0.10, 0.05, 0.02, 0.01):
        print(f"0 falls in {runs_needed(p)} runs -> rate <= {100 * p:g} %")
