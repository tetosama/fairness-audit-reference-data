"""Three ways to keep `budget` records out of a reference pool.

None of them looks at model predictions or witnesses. Uniform sampling uses
nothing, stratified sampling uses the sex-race stratum of each reference, and
greedy local coverage uses audit-to-reference distances.
"""
from __future__ import annotations

import numpy as np


def uniform_sample(pool_size: int, budget: int, rng: np.random.Generator) -> np.ndarray:
    """Uniform sample without replacement."""
    return rng.choice(pool_size, size=budget, replace=False)


def proportional_allocation(stratum_sizes: np.ndarray, budget: int) -> np.ndarray:
    """Split `budget` across strata in proportion to their size (largest-remainder rounding)."""
    exact = budget * stratum_sizes / stratum_sizes.sum()
    allocation = np.floor(exact).astype(int)
    remainder = budget - allocation.sum()
    if remainder > 0:
        # Give the leftover seats to the largest fractional parts; ties go to larger strata.
        order = np.lexsort((-stratum_sizes, -(exact - allocation)))
        allocation[order[:remainder]] += 1
    return allocation


def stratified_sample(strata: np.ndarray, budget: int, rng: np.random.Generator) -> np.ndarray:
    """Proportional stratified sample: each stratum keeps its population share."""
    labels, inverse = np.unique(strata, return_inverse=True)
    sizes = np.bincount(inverse, minlength=len(labels))
    allocation = proportional_allocation(sizes, budget)
    chosen = [
        rng.choice(np.flatnonzero(inverse == s), size=allocation[s], replace=False)
        for s in range(len(labels))
        if allocation[s] > 0
    ]
    return np.concatenate(chosen)


def coverage_value(D: np.ndarray, selected: np.ndarray, k: int, cap: int) -> int:
    """Objective of greedy local coverage: sum over audit individuals of
    min(cap, number of selected references among their k nearest references)."""
    neighbours = np.argpartition(D, k - 1, axis=1)[:, :k]
    is_selected = np.zeros(D.shape[1], dtype=bool)
    is_selected[selected] = True
    return int(np.minimum(is_selected[neighbours].sum(axis=1), cap).sum())


def greedy_coverage_order(D: np.ndarray, k: int, cap: int,
                          rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """Order the whole reference pool by greedy local coverage.

    Each audit individual x has a neighbourhood N_k(x): its k nearest references.
    Each step adds the reference that raises
        sum_x min(cap, |S intersect N_k(x)|)
    the most. The objective is monotone and submodular, so the greedy prefix of
    any length is within a factor (1 - 1/e) of the best set of that size.

    Once no reference adds coverage, the remaining references follow in uniform
    random order. The first `budget` entries of the returned order are the
    selection for that budget. Also returns the number of greedy (non-random) picks.
    Ties between equally good references are broken at random.
    """
    n_audit, n_ref = D.shape
    k = min(k, n_ref)
    neighbours = np.argpartition(D, k - 1, axis=1)[:, :k]
    member = np.zeros((n_audit, n_ref), dtype=bool)          # member[x, r]: r in N_k(x)
    member[np.arange(n_audit)[:, None], neighbours] = True

    gain = member.sum(axis=0).astype(np.int64)                # audit individuals r would still help
    covered = np.zeros(n_audit, dtype=np.int64)               # selected neighbours per audit individual
    available = np.ones(n_ref, dtype=bool)
    tie_break = rng.random(n_ref) * 0.5                       # gains are integers, so < 1 never reorders
    order: list[int] = []

    while True:
        score = np.where(available, gain + tie_break, -1.0)
        best = int(np.argmax(score))
        if not available[best] or gain[best] <= 0:
            break
        order.append(best)
        available[best] = False
        helped = np.flatnonzero(member[:, best] & (covered < cap))
        covered[helped] += 1
        saturated = helped[covered[helped] == cap]
        if saturated.size:
            gain -= member[saturated].sum(axis=0)

    rest = rng.permutation(np.flatnonzero(available))
    return np.concatenate([np.array(order, dtype=np.int64), rest]), len(order)
