"""Similarity metric and prediction model.

The metric is a Gower distance over the underwriting features only. Protected
attributes are never part of it. For two applicants a and b,

    d(a, b) = scale * (1/m) * [ sum_j |u_j(a) - u_j(b)|  +  sum_c 1{a_c != b_c} ]

where m is the number of features, u_j rescales numeric feature j to [0, 1]
using its 1st and 99th training percentiles (values outside are clipped), and
the second sum counts categorical mismatches. With scale = 1, d lies in [0, 1],
the same range as a difference between two predicted probabilities.

d is a weighted L1 distance on the rescaled features, so it is symmetric and
satisfies the triangle inequality. It is a pseudometric: two different
applicants can be at distance 0 (same categories, numeric values clipped to the
same point).
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression


class Rescaler:
    """Clip numeric features to training percentiles and rescale them to [0, 1]."""

    def fit(self, X_num: np.ndarray, lower: float = 1.0, upper: float = 99.0) -> "Rescaler":
        self.lo = np.percentile(X_num, lower, axis=0)
        self.hi = np.percentile(X_num, upper, axis=0)
        self.width = np.maximum(self.hi - self.lo, 1e-12)
        return self

    def transform(self, X_num: np.ndarray) -> np.ndarray:
        return (np.clip(X_num, self.lo, self.hi) - self.lo) / self.width


def gower_distance(U_a: np.ndarray, C_a: np.ndarray, U_b: np.ndarray, C_b: np.ndarray,
                   scale: float = 1.0) -> np.ndarray:
    """Pairwise distances between rows of a and rows of b.

    U_* are numeric features already rescaled to [0, 1]; C_* are category codes.
    Returns an array of shape (len(a), len(b)).
    """
    total = np.zeros((len(U_a), len(U_b)), dtype=np.float64)
    for j in range(U_a.shape[1]):
        total += np.abs(U_a[:, j][:, None] - U_b[:, j][None, :])
    for c in range(C_a.shape[1]):
        total += C_a[:, c][:, None] != C_b[:, c][None, :]
    n_features = U_a.shape[1] + C_a.shape[1]
    return scale * total / n_features


def one_hot(C: np.ndarray, n_levels: list[int]) -> np.ndarray:
    """One-hot encode category codes, dropping the first level of each feature."""
    blocks = [np.eye(n)[C[:, c]][:, 1:] for c, n in enumerate(n_levels)]
    return np.hstack(blocks)


class DenialModel:
    """Logistic regression for P(denied). It sees the same features as the metric."""

    def __init__(self, n_levels: list[int]):
        self.n_levels = n_levels
        self.clf = LogisticRegression(C=1.0, max_iter=5000)

    def _design(self, U: np.ndarray, C: np.ndarray) -> np.ndarray:
        return np.hstack([(U - self.mean) / self.std, one_hot(C, self.n_levels)])

    def fit(self, U: np.ndarray, C: np.ndarray, y: np.ndarray) -> "DenialModel":
        self.mean, self.std = U.mean(axis=0), np.maximum(U.std(axis=0), 1e-12)
        self.clf.fit(self._design(U, C), y)
        return self

    def predict_proba(self, U: np.ndarray, C: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(self._design(U, C))[:, 1]
