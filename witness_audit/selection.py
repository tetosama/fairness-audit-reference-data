"""Ways to keep `budget` records out of a reference pool.

None of them looks at the predictions for the reference records or at witnesses.
Uniform sampling uses nothing, stratified sampling uses the sex-race stratum of
each reference, and greedy local coverage uses audit-to-reference distances.
Borrowed-prediction coverage uses audit-to-reference distances and the model's
predictions for the audited people, which the auditor computes in any case.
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


def borrowed_predictions(D: np.ndarray, p_audit: np.ndarray, k: int) -> np.ndarray:
    """Estimate each reference's prediction as the mean prediction of its k nearest audit individuals."""
    k = min(k, D.shape[0])
    nearest = np.argpartition(D, k - 1, axis=0)[:k]          # k x n_ref indices into the audit set
    return p_audit[nearest].mean(axis=0)


def likely_witnesses(D: np.ndarray, p_audit: np.ndarray, eps: float, k: int, tau: float) -> np.ndarray:
    """Boolean matrix (audit x reference): pairs that would be witnesses, with margin above tau,
    if each reference had its borrowed prediction."""
    p_hat = borrowed_predictions(D, p_audit, k)
    return (np.abs(p_audit[:, None] - p_hat[None, :]) - D - eps) > tau


def borrowed_prediction_order(D: np.ndarray, p_audit: np.ndarray, eps: float, k: int, tau: float,
                              rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """Order the whole reference pool by borrowed-prediction coverage.

    Each reference borrows the prediction of its k nearest audit individuals. A pair
    (x, r) is a likely witness when it would be a witness under the borrowed prediction,
    with margin above tau. Each step adds the reference that gives a likely witness to the
    most audit individuals who have none yet, i.e. greedy maximum coverage
        sum_x min(1, |S intersect L(x)|)
    over the likely-witness sets L(x). Once no reference adds coverage, the remaining
    references follow in uniform random order. Ties are broken at random. Also returns
    the number of coverage (non-random) picks. The predictions for the references are
    never used.
    """
    M = likely_witnesses(D, p_audit, eps, k, tau)
    n_ref = D.shape[1]
    gain = M.sum(axis=0).astype(np.int64)
    tie_break = rng.random(n_ref) * 0.5
    available = np.ones(n_ref, dtype=bool)
    uncovered = np.ones(D.shape[0], dtype=bool)
    order: list[int] = []
    while True:
        score = np.where(available, gain + tie_break, -1.0)
        best = int(np.argmax(score))
        if not available[best] or gain[best] <= 0:
            break
        order.append(best)
        available[best] = False
        newly = np.flatnonzero(M[:, best] & uncovered)
        uncovered[newly] = False
        gain -= M[newly].sum(axis=0)
    rest = rng.permutation(np.flatnonzero(available))
    return np.concatenate([np.array(order, dtype=np.int64), rest]), len(order)
