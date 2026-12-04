"""Evaluation metrics and resampling statistics, implemented by hand.

Classification (positive class = 1 = ImprovedB):
    TP, FP, TN, FN from the confusion matrix
    accuracy           = (TP + TN) / N
    precision          = TP / (TP + FP)        recall (TPR) = TP / (TP + FN)
    specificity (TNR)  = TN / (TN + FP)
    balanced accuracy  = (TPR + TNR) / 2       (0.5 for any constant guess)
    F1                 = 2 precision recall / (precision + recall)

Regression:
    MAE  = mean |y_hat - y|          MSE = mean (y_hat - y)^2       RMSE = sqrt(MSE)
    R^2  = 1 - SSE / SST,  SST = sum (y - mean(y))^2   (0 = no better than the mean)

Layout bootstrap: the 10 scenarios on one ship are correlated, so confidence
intervals resample whole layouts with replacement (B times) and recompute the
statistic; the 2.5 % and 97.5 % quantiles form a 95 % percentile interval.

Sign test: under "no difference", each paired comparison favours either bot
with probability 1/2, so the number favouring one bot is Binomial(n, 1/2).
"""
from __future__ import annotations

import math

import numpy as np


def confusion(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    return {"TP": int(((y_true == 1) & (y_pred == 1)).sum()),
            "FP": int(((y_true == 0) & (y_pred == 1)).sum()),
            "TN": int(((y_true == 0) & (y_pred == 0)).sum()),
            "FN": int(((y_true == 1) & (y_pred == 0)).sum())}


def classification_metrics(y_true, y_pred) -> dict:
    c = confusion(y_true, y_pred)
    TP, FP, TN, FN = c["TP"], c["FP"], c["TN"], c["FN"]
    N = TP + FP + TN + FN
    div = lambda a, b: a / b if b else 0.0  # noqa: E731
    precision, recall, tnr = div(TP, TP + FP), div(TP, TP + FN), div(TN, TN + FP)
    return {**c, "accuracy": div(TP + TN, N), "balanced_accuracy": (recall + tnr) / 2,
            "precision": precision, "recall": recall, "specificity": tnr,
            "f1": div(2 * precision * recall, precision + recall)}


def regression_metrics(y_true, y_pred) -> dict:
    y, p = np.asarray(y_true, dtype=np.float64), np.asarray(y_pred, dtype=np.float64)
    e = p - y
    mse = float((e ** 2).mean())
    sst = float(((y - y.mean()) ** 2).sum())
    return {"MAE": float(np.abs(e).mean()), "MSE": mse, "RMSE": math.sqrt(mse),
            "R2": 1.0 - float((e ** 2).sum()) / sst if sst > 0 else 0.0, "n": int(len(y))}


def layout_bootstrap(values, layout_ids, stat=np.mean, B: int = 10_000, seed: int = 0):
    """95 % percentile CI for stat(values), resampling whole layouts."""
    values, layout_ids = np.asarray(values, dtype=np.float64), np.asarray(layout_ids)
    groups = [values[layout_ids == g] for g in np.unique(layout_ids)]
    rng = np.random.default_rng(seed)
    G = len(groups)
    est = np.empty(B)
    for i in range(B):
        pick = rng.integers(G, size=G)
        est[i] = stat(np.concatenate([groups[j] for j in pick]))
    lo, hi = np.quantile(est, [0.025, 0.975])
    return float(stat(values)), float(lo), float(hi)


def sign_test(n_first: int, n_second: int) -> float:
    """Two-sided exact sign test p-value (ties excluded beforehand)."""
    n, k = n_first + n_second, min(n_first, n_second)
    if n == 0:
        return 1.0
    # log-space sum of binomial probabilities, to stay accurate for large n
    logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2)
            for i in range(k + 1)]
    m = max(logs)
    tail = math.exp(m) * sum(math.exp(v - m) for v in logs)
    return min(1.0, 2 * tail)


def cohens_d(a, b) -> float:
    """Standardised mean difference (mean_a - mean_b) / pooled std."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    pooled = math.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
                       / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / pooled) if pooled > 0 else 0.0
