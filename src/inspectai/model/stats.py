"""Small statistics helpers for timing samples (NumPy only)."""

from __future__ import annotations

import math
from typing import Any, Dict, Sequence

import numpy as np


def summary(xs: Sequence[float], seed: int = 0) -> Dict[str, Any]:
    """Median, mean, std and a bootstrap 95% confidence interval of the median."""
    a = np.asarray(xs, dtype=np.float64)
    if a.size == 0:
        return {}
    lo, hi = _boot_ci(a, seed)
    return {
        "n": int(a.size),
        "median": float(np.median(a)),
        "mean": float(a.mean()),
        "std": float(a.std(ddof=1)) if a.size > 1 else 0.0,
        "min": float(a.min()),
        "max": float(a.max()),
        "ci95_median": [lo, hi],
    }


def _boot_ci(a: np.ndarray, seed: int, reps: int = 2000):
    if a.size < 2:
        return float(a[0]), float(a[0])
    rng = np.random.default_rng(seed)
    meds = np.median(a[rng.integers(0, a.size, size=(reps, a.size))], axis=1)
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def mann_whitney_p(a: Sequence[float], b: Sequence[float]) -> float:
    """Two-sided Mann-Whitney U test p-value (normal approximation with tie correction)."""
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    n1, n2 = x.size, y.size
    if n1 == 0 or n2 == 0:
        return 1.0
    allv = np.concatenate([x, y])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty_like(allv)
    sorted_v = allv[order]
    i = 0
    tie_term = 0.0
    while i < allv.size:
        j = i
        while j + 1 < allv.size and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        t = j - i + 1
        tie_term += t ** 3 - t
        i = j + 1
    u1 = ranks[:n1].sum() - n1 * (n1 + 1) / 2
    mu = n1 * n2 / 2
    n = n1 + n2
    sigma = math.sqrt(n1 * n2 / 12 * ((n + 1) - tie_term / (n * (n - 1)))) if n > 1 else 0.0
    if sigma == 0:
        return 1.0
    z = (abs(u1 - mu) - 0.5) / sigma
    return float(math.erfc(max(z, 0.0) / math.sqrt(2)))


def compare(a: Sequence[float], b: Sequence[float], seed: int = 0) -> Dict[str, Any]:
    """How b compares with a: ratio of medians b/a with a bootstrap 95% CI, and a significance test."""
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if x.size == 0 or y.size == 0 or np.median(x) == 0:
        return {}
    rng = np.random.default_rng(seed)
    reps = 2000
    mx = np.median(x[rng.integers(0, x.size, size=(reps, x.size))], axis=1)
    my = np.median(y[rng.integers(0, y.size, size=(reps, y.size))], axis=1)
    ratios = my / np.where(mx == 0, np.nan, mx)
    lo, hi = np.nanpercentile(ratios, [2.5, 97.5])
    p = mann_whitney_p(x, y)
    ratio = float(np.median(y) / np.median(x))
    significant = bool(p < 0.05 and not (lo <= 1.0 <= hi))
    return {"ratio": ratio, "ci95": [float(lo), float(hi)], "p_value": p, "significant": significant}
