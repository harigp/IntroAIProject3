"""K-means clustering and the silhouette score, implemented with NumPy.

K-means minimises the within-cluster sum of squares (WCSS, "inertia")

    J = sum_i || x_i - mu_{c(i)} ||^2

by alternating two steps until the assignments stop changing:
    assignment: c(i) = argmin_k || x_i - mu_k ||^2
    update:     mu_k = mean of the points assigned to cluster k
Each step can only lower J, so the loop converges, but only to a local
minimum, so it is restarted n_init times and the lowest-J run is kept.

Initialisation is k-means++: the first centre is a random point; each next
centre is a point chosen with probability proportional to its squared
distance to the nearest centre already chosen, which spreads the centres out.

Empty cluster: if a cluster loses all its points, its centre is moved to the
point that is currently farthest from its own centre.

Silhouette of point i (a = mean distance to the other points of its cluster,
b = smallest mean distance to the points of another cluster):
    s(i) = (b - a) / max(a, b),   in [-1, 1]; the score is the mean of s(i).
Near 1: tight, well-separated clusters. Near 0: clusters overlap.
"""
from __future__ import annotations

import numpy as np


def squared_distances(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    """||x - c||^2 for every row of X and C, via ||x||^2 - 2 x.c + ||c||^2."""
    d = (X ** 2).sum(axis=1)[:, None] - 2 * X @ C.T + (C ** 2).sum(axis=1)[None, :]
    return np.maximum(d, 0.0)


class KMeans:
    def __init__(self, k: int, n_init: int = 10, max_iter: int = 300, tol: float = 1e-8,
                 seed: int = 0):
        self.k, self.n_init, self.max_iter, self.tol, self.seed = k, n_init, max_iter, tol, seed

    def _init_centres(self, X, rng):
        centres = [X[rng.integers(len(X))]]
        d2 = squared_distances(X, np.array(centres))[:, 0]
        for _ in range(1, self.k):
            p = d2 / d2.sum() if d2.sum() > 0 else None
            centres.append(X[rng.choice(len(X), p=p)])
            d2 = np.minimum(d2, squared_distances(X, centres[-1][None, :])[:, 0])
        return np.array(centres)

    def _run(self, X, rng):
        C = self._init_centres(X, rng)
        prev = np.inf
        for it in range(1, self.max_iter + 1):
            D = squared_distances(X, C)
            labels = D.argmin(axis=1)
            inertia = D[np.arange(len(X)), labels].sum()
            for j in range(self.k):
                members = labels == j
                if members.any():
                    C[j] = X[members].mean(axis=0)
                else:                              # empty cluster
                    far = D[np.arange(len(X)), labels].argmax()
                    C[j] = X[far]
                    labels[far] = j
            if prev - inertia <= self.tol * max(1.0, prev):
                break
            prev = inertia
        D = squared_distances(X, C)
        labels = D.argmin(axis=1)
        return C, labels, float(D[np.arange(len(X)), labels].sum()), it

    def fit(self, X: np.ndarray) -> "KMeans":
        X = np.asarray(X, dtype=np.float64)
        rng = np.random.default_rng(self.seed)
        best = None
        for _ in range(self.n_init):
            run = self._run(X, rng)
            if best is None or run[2] < best[2]:
                best = run
        self.centres_, self.labels_, self.inertia_, self.n_iter_ = best
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return squared_distances(np.asarray(X, dtype=np.float64), self.centres_).argmin(axis=1)


def silhouette_score(X: np.ndarray, labels: np.ndarray, chunk: int = 1000) -> float:
    """Mean silhouette; O(N^2) distances, computed in chunks of rows."""
    X = np.asarray(X, dtype=np.float64)
    labels = np.asarray(labels)
    ks = np.unique(labels)
    if len(ks) < 2:
        return 0.0
    counts = np.array([(labels == k).sum() for k in ks])
    s = np.empty(len(X))
    for start in range(0, len(X), chunk):
        D = np.sqrt(squared_distances(X[start:start + chunk], X))
        sums = np.stack([D[:, labels == k].sum(axis=1) for k in ks], axis=1)
        own = np.searchsorted(ks, labels[start:start + chunk])
        rows = np.arange(len(own))
        n_own = counts[own] - 1
        a = np.where(n_own > 0, sums[rows, own] / np.maximum(n_own, 1), 0.0)
        mean_other = sums / counts[None, :]
        mean_other[rows, own] = np.inf
        b = mean_other.min(axis=1)
        s[start:start + chunk] = np.where(n_own > 0, (b - a) / np.maximum(a, b), 0.0)
    return float(s.mean())
