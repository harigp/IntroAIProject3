"""Binary logistic regression trained by gradient descent (NumPy only).

Model:   p_i = sigma(w . x_i + b),   sigma(z) = 1 / (1 + e^-z)
Loss (weighted binary cross-entropy with L2 penalty):

    L(w, b) = -(1/W) sum_i u_i [ y_i log p_i + (1 - y_i) log(1 - p_i) ] + (lambda/2) ||w||^2

where u_i is a sample weight and W = sum_i u_i. With class_weight="balanced",
u_i = N / (2 N_{y_i}), so both classes count equally even when one has 3x
more states. Gradients (the sigmoid's derivative cancels neatly):

    dL/dw = (1/W) X^T [u * (p - y)] + lambda w
    dL/db = (1/W) sum_i u_i (p_i - y_i)

Update: w <- w - eta dL/dw,  b <- b - eta dL/db, for a fixed number of full-batch
epochs (inputs should be standardised so one learning rate suits every weight).
"""
from __future__ import annotations

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable: never computes exp of a large positive number."""
    out = np.empty_like(z, dtype=np.float64)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


class LogisticRegression:
    def __init__(self, lr: float = 0.5, epochs: int = 500, l2: float = 0.0,
                 class_weight: str | None = "balanced"):
        self.lr, self.epochs, self.l2, self.class_weight = lr, epochs, l2, class_weight

    def _weights(self, y):
        if self.class_weight != "balanced":
            return np.ones(len(y))
        n1 = y.sum()
        n0 = len(y) - n1
        return np.where(y == 1, len(y) / (2 * n1), len(y) / (2 * n0))

    def loss_and_grad(self, X, y, u, w, b):
        p = sigmoid(X @ w + b)
        eps = 1e-12
        W = u.sum()
        loss = -(u * (y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))).sum() / W \
            + 0.5 * self.l2 * (w @ w)
        r = u * (p - y)
        return loss, X.T @ r / W + self.l2 * w, r.sum() / W

    def fit(self, X, y, X_val=None, y_val=None) -> "LogisticRegression":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        u = self._weights(y)
        self.w = np.zeros(X.shape[1])
        self.b = 0.0
        self.history = {"train_loss": [], "val_loss": []}
        if X_val is not None:
            Xv, yv = np.asarray(X_val, dtype=np.float64), np.asarray(y_val, dtype=np.float64)
            uv = self._weights(yv)
        for _ in range(self.epochs):
            loss, gw, gb = self.loss_and_grad(X, y, u, self.w, self.b)
            self.w -= self.lr * gw
            self.b -= self.lr * gb
            self.history["train_loss"].append(loss)
            if X_val is not None:
                self.history["val_loss"].append(self.loss_and_grad(Xv, yv, uv, self.w, self.b)[0])
        return self

    def predict_proba(self, X) -> np.ndarray:
        return sigmoid(np.asarray(X, dtype=np.float64) @ self.w + self.b)

    def predict(self, X, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)
