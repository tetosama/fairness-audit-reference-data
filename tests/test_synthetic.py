"""Correctness checks on synthetic data where the right answer is known."""
from itertools import combinations

import numpy as np

from witness_audit.metric import Rescaler, gower_distance
from witness_audit.selection import (borrowed_prediction_order, borrowed_predictions, coverage_value,
                                     greedy_coverage_order, likely_witnesses, proportional_allocation,
                                     stratified_sample, uniform_sample)
from witness_audit.witness import retention, severity, uniform_survival_probability


def test_gower_distance_known_values():
    U_a, C_a = np.array([[0.0, 0.0]]), np.array([[0]])
    U_b, C_b = np.array([[1.0, 0.5], [0.0, 0.0]]), np.array([[1], [0]])
    D = gower_distance(U_a, C_a, U_b, C_b)
    assert np.allclose(D, [[(1.0 + 0.5 + 1) / 3, 0.0]])
    assert np.allclose(gower_distance(U_a, C_a, U_b, C_b, scale=2.0), 2 * D)


def test_gower_distance_is_a_pseudometric():
    rng = np.random.default_rng(0)
    U, C = rng.random((40, 3)), rng.integers(0, 3, size=(40, 2))
    D = gower_distance(U, C, U, C)
    assert np.allclose(D, D.T) and np.allclose(np.diag(D), 0) and D.max() <= 1
    # Triangle inequality for every triple.
    assert (D[:, :, None] <= D[:, None, :] + D[None, :, :].transpose(0, 2, 1) + 1e-12).all()


def test_rescaler_clips_to_unit_interval():
    X = np.arange(101, dtype=float)[:, None]
    scaler = Rescaler().fit(X)
    assert np.allclose(scaler.transform(np.array([[-50.0], [1.0], [50.0], [99.0], [500.0]])).ravel(),
                       [0, 0, 0.5, 1, 1])


def test_witnesses_match_hand_computed_example():
    p_audit, p_ref = np.array([0.9, 0.5]), np.array([0.1, 0.5, 0.86])
    D = np.array([[0.3, 0.1, 0.0], [0.5, 0.0, 0.2]])
    W = severity(p_audit, p_ref, D, eps=0.05) > 0
    # x0: |0.9-0.1|=0.8 > 0.35 yes; |0.9-0.5|=0.4 > 0.15 yes; 0.04 > 0.05 no.
    # x1: 0.4 > 0.55 no; 0 > 0.05 no; 0.36 > 0.25 yes.
    assert W.tolist() == [[True, True, False], [False, False, True]]
    assert retention(W, np.array([2])) == (1, 2)
    assert retention(W, np.array([0, 1])) == (1, 2)
    assert retention(W, np.array([0, 2])) == (2, 2)
    assert retention(W, np.array([2]), mask=np.array([True, False])) == (0, 1)


def test_full_budget_keeps_every_witness():
    rng = np.random.default_rng(1)
    W = rng.random((50, 200)) < 0.02
    D = rng.random((50, 200))
    strata = rng.integers(0, 4, size=200)
    order, _ = greedy_coverage_order(D, k=10, cap=2, rng=rng)
    borrowed, _ = borrowed_prediction_order(D, rng.random(50), 0.05, 3, 0.0, rng)
    for selected in (uniform_sample(200, 200, rng), stratified_sample(strata, 200, rng), order[:200], borrowed):
        assert sorted(selected.tolist()) == list(range(200))
        kept, denominator = retention(W, selected)
        assert kept == denominator


def test_proportional_allocation():
    sizes = np.array([700, 200, 90, 10])
    for budget in (1, 10, 37, 100, 1000):
        allocation = proportional_allocation(sizes, budget)
        assert allocation.sum() == budget and (allocation <= sizes).all()
        assert np.abs(allocation - budget * sizes / 1000).max() < 1
    assert proportional_allocation(sizes, 100).tolist() == [70, 20, 9, 1]


def test_stratified_sample_respects_strata():
    rng = np.random.default_rng(2)
    strata = np.repeat(["a", "b", "c"], [600, 300, 100])
    selected = stratified_sample(strata, 50, rng)
    assert len(set(selected.tolist())) == 50
    labels, counts = np.unique(strata[selected], return_counts=True)
    assert dict(zip(labels.tolist(), counts.tolist())) == {"a": 30, "b": 15, "c": 5}


def test_uniform_sampling_matches_hypergeometric_formula():
    rng = np.random.default_rng(3)
    pool, budget = 300, 30
    W = np.zeros((4, pool), dtype=bool)
    for row, n_witnesses in enumerate([1, 3, 10, 40]):
        W[row, rng.choice(pool, n_witnesses, replace=False)] = True
    expected = uniform_survival_probability(W.sum(axis=1), pool, budget)
    # Closed form for one witness: n / N.
    assert np.isclose(expected[0], budget / pool)
    trials = 20000
    hits = np.zeros(4)
    for _ in range(trials):
        hits += W[:, uniform_sample(pool, budget, rng)].any(axis=1)
    standard_error = np.sqrt(expected * (1 - expected) / trials)
    assert (np.abs(hits / trials - expected) < 4 * standard_error + 1e-9).all()


def test_greedy_first_pick_and_approximation_bound():
    rng = np.random.default_rng(4)
    D = rng.random((12, 9))
    k, cap = 3, 1
    order, n_greedy = greedy_coverage_order(D, k, cap, rng)
    assert sorted(order.tolist()) == list(range(9)) and 1 <= n_greedy <= 9

    # The first pick covers as many audit individuals as any single reference can.
    best_single = max(coverage_value(D, np.array([r]), k, cap) for r in range(9))
    assert coverage_value(D, order[:1], k, cap) == best_single

    values = [coverage_value(D, order[:b], k, cap) for b in range(1, 10)]
    assert values == sorted(values)                       # monotone in the budget
    for budget in (2, 3, 4):
        optimum = max(coverage_value(D, np.array(s), k, cap) for s in combinations(range(9), budget))
        assert coverage_value(D, order[:budget], k, cap) >= (1 - 1 / np.e) * optimum


def test_greedy_respects_cap():
    # Two audit individuals share one nearest reference. With cap 1, picking it saturates both.
    D = np.array([[0.0, 0.9, 0.8], [0.0, 0.7, 0.9]])
    order, n_greedy = greedy_coverage_order(D, k=1, cap=1, rng=np.random.default_rng(5))
    assert order[0] == 0 and n_greedy == 1


def test_borrowed_predictions_and_likely_witnesses():
    # Two audit individuals far apart in prediction; reference 0 sits next to x0, reference 1 next to x1.
    D = np.array([[0.0, 0.2, 0.9], [0.2, 0.0, 0.9]])
    p_audit = np.array([0.1, 0.8])
    assert np.allclose(borrowed_predictions(D, p_audit, k=1), [0.1, 0.8, 0.1])
    assert np.allclose(borrowed_predictions(D, p_audit, k=2), [0.45, 0.45, 0.45])
    M = likely_witnesses(D, p_audit, eps=0.05, k=1, tau=0.0)
    # x0 vs r1: |0.1-0.8| - 0.2 - 0.05 = 0.45 > 0; x1 vs r0: same. Far reference r2: 0.7 - 0.95 < 0.
    assert M.tolist() == [[False, True, False], [True, False, False]]


def test_borrowed_order_covers_then_fills():
    D = np.array([[0.0, 0.2, 0.9, 0.95], [0.2, 0.0, 0.9, 0.95]])
    p_audit = np.array([0.1, 0.8])
    order, n_cover = borrowed_prediction_order(D, p_audit, eps=0.05, k=1, tau=0.0, rng=np.random.default_rng(6))
    assert sorted(order.tolist()) == [0, 1, 2, 3]
    assert n_cover == 2 and set(order[:2].tolist()) == {0, 1}       # one likely witness for each person


def test_adult_loader_merges_files_and_drops_unknowns(tmp_path):
    from witness_audit.data import load_adult

    train = (
        "39, State-gov, 77516, Bachelors, 13, Never-married, Adm-clerical, Not-in-family, White, Male, 2174, 0, 40, United-States, <=50K\n"
        "50, ?, 83311, Bachelors, 13, Married-civ-spouse, ?, Husband, White, Male, 0, 0, 13, United-States, <=50K\n"
    )
    test = (
        "|1x3 Cross validator\n"
        "44, Private, 160323, Some-college, 10, Married-civ-spouse, Sales, Wife, Black, Female, 0, 0, 40, United-States, >50K.\n"
    )
    (tmp_path / "adult.data").write_text(train)
    (tmp_path / "adult.test").write_text(test)
    data = load_adult(str(tmp_path))
    assert len(data) == 2                                  # the row with "?" is dropped
    assert data.y.tolist() == [0, 1]                       # ">50K." in the test file counts as 1
    assert data.group.tolist() == ["White/Male", "Black/Female"]
    assert data.X_num[0].tolist() == [39.0, 13.0, 40.0, float(np.log1p(2174)), 0.0]
