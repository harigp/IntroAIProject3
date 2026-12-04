"""Principal Component Analysis, implemented with NumPy linear algebra.

Given data X (N x d), PCA finds orthonormal directions v_1, v_2, ... along
which the centred data varies the most.

    1. Centre:      X_c = X - mean(X)
    2. Covariance:  C = X_c^T X_c / (N - 1)                       (d x d)
    3. Eigen-decomposition C v_i = lambda_i v_i, sorted so lambda_1 >= lambda_2 >= ...
       lambda_i is the variance of the data along v_i.
    4. Project:     Z = X_c [v_1 ... v_k]                          (N x k)
    5. Explained-variance ratio of component i: lambda_i / sum_j lambda_j.

method="eigh"  : steps 2-3 exactly (fine when d is small, e.g. 13 features).
method="svd"   : X_c = U S V^T, so C = V (S^2 / (N-1)) V^T: the right singular
                 vectors are the principal directions and lambda_i = s_i^2/(N-1).
                 No d x d matrix is formed.
method="randomized": the raw grids have d = 5,043, so the full SVD is slow.
    Randomized SVD (Halko, Martinsson & Tropp 2011) finds only the top k:
      a. Y = X_c Omega with a random Gaussian Omega (d x (k + p));
         Y's columns span (approximately) the top-k column space of X_c;
      b. q power iterations Y <- X_c (X_c^T Y), re-orthonormalised each time,
         sharpen that approximation;
      c. Q = orthonormal basis of Y (QR); B = Q^T X_c is small ((k+p) x d);
      d. SVD of B gives the top singular vectors of X_c.
    The total variance (for the ratios) is the sum of squares of X_c / (N - 1),
    which is exact and needs no decomposition.
"""
from __future__ import annotations

import numpy as np


class PCA:
    def __init__(self, n_components: int, method: str = "eigh", oversample: int = 10,
                 power_iters: int = 4, seed: int = 0):
        if method not in ("eigh", "svd", "randomized"):
            raise ValueError("method must be eigh, svd or randomized")
        self.k, self.method = int(n_components), method
        self.oversample, self.power_iters, self.seed = oversample, power_iters, seed

    def fit(self, X: np.ndarray) -> "PCA":
        X = np.asarray(X, dtype=np.float64)
        N, d = X.shape
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_
        self.total_variance_ = float((Xc ** 2).sum() / (N - 1))
        k = min(self.k, d, N)
        if self.method == "eigh":
            C = Xc.T @ Xc / (N - 1)
            vals, vecs = np.linalg.eigh(C)              # ascending order
            order = np.argsort(vals)[::-1][:k]
            variances, comps = vals[order], vecs[:, order].T
        elif self.method == "svd":
            _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
            variances, comps = s[:k] ** 2 / (N - 1), Vt[:k]
        else:
            s, Vt = randomized_svd(Xc, k, self.oversample, self.power_iters, self.seed)
            variances, comps = s ** 2 / (N - 1), Vt
        # Sign convention: largest-magnitude loading of each component is positive.
        signs = np.sign(comps[np.arange(len(comps)), np.abs(comps).argmax(axis=1)])
        self.components_ = comps * signs[:, None]          # (k, d), rows = directions
        self.explained_variance_ = np.maximum(variances, 0.0)
        self.explained_variance_ratio_ = self.explained_variance_ / self.total_variance_
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, dtype=np.float64) - self.mean_) @ self.components_.T

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def randomized_svd(A: np.ndarray, k: int, oversample: int = 10, power_iters: int = 4,
                   seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Top-k singular values and right singular vectors (k x d) of A."""
    rng = np.random.default_rng(seed)
    m, d = A.shape
    L = min(k + oversample, min(m, d))
    Y = A @ rng.standard_normal((d, L))
    Q, _ = np.linalg.qr(Y)
    for _ in range(power_iters):
        Z, _ = np.linalg.qr(A.T @ Q)
        Q, _ = np.linalg.qr(A @ Z)
    B = Q.T @ A                                             # (L, d)
    _, s, Vt = np.linalg.svd(B, full_matrices=False)
    return s[:k], Vt[:k]
