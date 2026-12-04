"""Multivariable linear regression trained by gradient descent (NumPy only).

Model:  y_hat_i = w . x_i + b
Loss (mean squared error with L2 penalty on w, not on b):

    L(w, b) = (1/N) sum_i (y_hat_i - y_i)^2 + lambda ||w||^2

Gradients:
    dL/dw = (2/N) X^T (y_hat - y) + 2 lambda w
    dL/db = (2/N) sum_i (y_hat_i - y_i)

Update: w <- w - eta dL/dw, b <- b - eta dL/db (full batch, fixed epochs).
The loss is a convex quadratic, so with a small enough eta gradient descent
reaches the same answer as the closed form (normal equations)

    [w; b] = (A^T A + N lambda D)^{-1} A^T y,   A = [X 1],  D = diag(1..1, 0),

which ``closed_form`` computes; the tests use it to check gradient descent.
The bias starts at mean(y), so training does not spend epochs finding the level.
"""
from __future__ import annotations

import numpy as np


class LinearRegression:
    def __init__(self, lr: float = 0.1, epochs: int = 2000, l2: float = 0.0):
        self.lr, self.epochs, self.l2 = lr, epochs, l2

    def loss_and_grad(self, X, y, w, b):
        r = X @ w + b - y
        N = len(y)
        loss = (r @ r) / N + self.l2 * (w @ w)
        return loss, 2 * X.T @ r / N + 2 * self.l2 * w, 2 * r.sum() / N

    def fit(self, X, y, X_val=None, y_val=None) -> "LinearRegression":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.w = np.zeros(X.shape[1])
        self.b = float(y.mean())
        self.history = {"train_mse": [], "val_mse": []}
        for _ in range(self.epochs):
            loss, gw, gb = self.loss_and_grad(X, y, self.w, self.b)
            self.w -= self.lr * gw
            self.b -= self.lr * gb
            self.history["train_mse"].append(loss - self.l2 * (self.w @ self.w))
            if X_val is not None:
                rv = self.predict(X_val) - y_val
                self.history["val_mse"].append(float(rv @ rv) / len(rv))
        return self

    def predict(self, X) -> np.ndarray:
        return np.asarray(X, dtype=np.float64) @ self.w + self.b


def closed_form(X, y, l2: float = 0.0) -> tuple[np.ndarray, float]:
    """Exact minimiser of the same loss, for checking gradient descent."""
    X = np.asarray(X, dtype=np.float64)
    N, d = X.shape
    A = np.hstack([X, np.ones((N, 1))])
    D = np.eye(d + 1)
    D[-1, -1] = 0.0
    theta = np.linalg.solve(A.T @ A + N * l2 * D, A.T @ np.asarray(y, dtype=np.float64))
    return theta[:-1], float(theta[-1])
