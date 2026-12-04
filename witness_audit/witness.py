"""Violation witnesses and retention.

Reference r is a witness for audit individual x when

    |p(x) - p(r)| > d(x, r) + eps.

|p(x) - p(r)| is the total variation distance between the two Bernoulli
predictions, so a witness is a pair that breaks the Lipschitz condition of
metric-based individual fairness (Dwork et al., 2012) by more than eps.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import hypergeom


def severity(p_audit: np.ndarray, p_ref: np.ndarray, D: np.ndarray, eps: float) -> np.ndarray:
    """Margin by which each (audit, reference) pair breaks the condition. Positive = witness."""
    return np.abs(p_audit[:, None] - p_ref[None, :]) - D - eps


def retention(W: np.ndarray, selected: np.ndarray, mask: np.ndarray | None = None) -> tuple[int, int]:
    """Count audit individuals that keep a witness after reducing the reference pool.

    W is the boolean witness matrix (audit x reference) and `selected` holds the
    indices of the retained references. Returns (retained, denominator), where
    the denominator is the number of audit individuals in `mask` that have at
    least one witness in the full pool. The rate is undefined if it is 0.
    """
    has_full = W.any(axis=1)
    if mask is not None:
        has_full = has_full & mask
    kept = W[:, selected].any(axis=1) & has_full
    return int(kept.sum()), int(has_full.sum())


def uniform_survival_probability(n_witnesses: np.ndarray, pool_size: int, budget: int) -> np.ndarray:
    """P(a uniform sample of `budget` references, without replacement, keeps >= 1 witness).

    For an individual with w witnesses among N references this is
    1 - C(N - w, n) / C(N, n), the upper tail of a hypergeometric distribution.
    """
    return hypergeom.sf(0, pool_size, n_witnesses, budget)
