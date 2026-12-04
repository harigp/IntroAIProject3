"""Phase 3 report on the engineered features: statistics, correlations, redundancy.

Everything here uses TRAINING layouts only, and non-terminal states only (a
terminal state is the trivial "found" state, identical for both bots).
Correlations use an equal-size random sample from each bot, so the baseline's
3x more numerous states do not dominate.

Redundancy rule (applied in this order):
  1. drop a feature whose training standard deviation is ~0 (a constant);
  2. for every pair with |r| >= REDUNDANT_R, keep the feature that comes first
     in KEEP_PRIORITY and drop the other (deterministic).
The kept list is saved as feature_selection.json and used by all models.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .config import RESULTS_DIR
from .episodes import STRATEGY_NAMES, EpisodeDataset
from .features import FEATURE_INFO, load_features
from .split import load_split, part_masks

REDUNDANT_R = 0.98
SAMPLE_PER_STRATEGY = 50_000
# Feature order, except that mean_prob (= 1 / n_open exactly) goes after
# n_open: the open-cell count is the easier one to interpret.
KEEP_PRIORITY = [n for n in FEATURE_INFO if n != "mean_prob"] + ["mean_prob"]


def correlation_matrix(X: np.ndarray) -> np.ndarray:
    """Pearson r_ij = sum_k z_ki z_kj / N with z = standardised columns
    (computed by hand; constant columns get r = 0 with everything else)."""
    X = np.asarray(X, dtype=np.float64)
    std = X.std(axis=0)
    Z = (X - X.mean(axis=0)) / np.where(std > 0, std, 1.0)
    R = Z.T @ Z / len(X)
    R[:, std == 0] = 0.0
    R[std == 0, :] = 0.0
    np.fill_diagonal(R, 1.0)
    return R


def select_features(names, X_train, R) -> tuple[list[str], list[dict]]:
    std = X_train.std(axis=0)
    dropped = []
    keep = [True] * len(names)
    for j, s in enumerate(std):
        if s < 1e-9 * max(1.0, abs(X_train[:, j]).max()):
            keep[j] = False
            dropped.append({"feature": names[j], "reason": "constant on training data"})
    order = [names.index(n) for n in KEEP_PRIORITY if n in names]
    for pos, j in enumerate(order):
        if not keep[j]:
            continue
        for i in order[:pos]:
            if keep[i] and abs(R[i, j]) >= REDUNDANT_R:
                keep[j] = False
                dropped.append({"feature": names[j],
                                "reason": f"|r| = {abs(R[i, j]):.3f} with {names[i]}"})
                break
    return [n for n, k in zip(names, keep) if k], dropped


def run(data_dir) -> dict:
    from . import plots
    plt = plots.plt

    data_dir = Path(data_dir)
    ds = EpisodeDataset(data_dir)
    X, names = load_features(data_dir)
    split = load_split(data_dir / "split.json")
    st = ds.states
    train = part_masks(st["layout_id"], split)["train"] & (st["is_terminal"] == 0)

    rng = np.random.default_rng(0)
    pools = [np.flatnonzero(train & (st["strategy"] == lab)) for lab in range(len(STRATEGY_NAMES))]
    per_bot = min(SAMPLE_PER_STRATEGY, *(len(p) for p in pools))
    sample = np.concatenate([rng.choice(p, size=per_bot, replace=False) for p in pools])
    Xs = X[sample]
    R = correlation_matrix(Xs)
    kept, dropped = select_features(names, Xs, R)

    out_dir = RESULTS_DIR / ds.config.name
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)
    rows = []
    Xt = X[train]
    for j, name in enumerate(names):
        row = {"feature": name, "definition": FEATURE_INFO[name],
               "train_mean": Xt[:, j].mean(), "train_std": Xt[:, j].std(),
               "min": Xt[:, j].min(), "max": Xt[:, j].max()}
        for lab, s in enumerate(STRATEGY_NAMES):
            row[f"mean_{s}"] = Xt[st["strategy"][train] == lab, j].mean()
        others = np.abs(R[j]).copy()
        others[j] = -1
        row["most_correlated"] = f"{names[int(others.argmax())]} ({R[j, others.argmax()]:+.2f})"
        row["kept"] = int(name in kept)
        rows.append(row)
    with open(out_dir / "tables" / "feature_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    np.savetxt(out_dir / "tables" / "feature_correlation.csv", R, delimiter=",",
               header=",".join(names), fmt="%.4f", comments="")
    selection = {"kept": kept, "dropped": dropped, "rule_abs_r": REDUNDANT_R,
                 "sample_per_strategy": per_bot}
    (data_dir / "feature_selection.json").write_text(json.dumps(selection, indent=2))
    (out_dir / "tables" / "feature_selection.json").write_text(json.dumps(selection, indent=2))

    # Correlation heatmap
    fig, ax = plt.subplots(figsize=(7.4, 6.4))
    im = ax.imshow(R, cmap=plots.DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=60, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.grid(False)
    for i in range(len(names)):
        for j in range(len(names)):
            if i != j and abs(R[i, j]) >= 0.8:
                ax.text(j, i, f"{R[i, j]:.2f}", ha="center", va="center", fontsize=5.5,
                        color="white" if abs(R[i, j]) > 0.9 else "#222222")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
    ax.set_title("Correlation of engineered features\n(training layouts, non-terminal states, "
                 f"{per_bot:,} per bot; |r| ≥ 0.8 labelled)")
    plots.save(fig, out_dir / "figures" / "feature_correlation.png")
    return {"kept": kept, "dropped": dropped, "out_dir": str(out_dir)}
