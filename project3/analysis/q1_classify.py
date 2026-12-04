"""Question 1, Part E: can a classifier tell which bot produced a state?

Target y = 1 for ImprovedB, 0 for BaselineB. Inputs: the 13 kept features of
one non-terminal state (no counters, no time step, no LostBot location).
Train on training layouts, choose the L2 strength on validation layouts, report
once on the untouched test layouts.

The baseline bot makes about 3x more states, so the loss is class-weighted
("balanced": each class contributes half of the total weight). We report
balanced accuracy as the headline number: any constant guess scores exactly
0.5 on it, whatever the class shares.

Comparison points:
  * majority class (always "baseline");
  * random guess with the training class shares;
  * logistic regression on the 13 features;
  * logistic regression on the top 20 PCs of the raw 3 x 41 x 41 grid;
  * a small PyTorch MLP on the 13 features (non-linear check).
"""
from __future__ import annotations

import numpy as np

from .. import plots
from ..algorithms.logistic import LogisticRegression
from ..algorithms.metrics import classification_metrics
from ..algorithms.pca import PCA
from ..split import Standardizer
from .common import STAGES, Data, per_episode_sample
from .q1_unsupervised import raw_matrix

plt = plots.plt
L2_GRID = (0.0, 1e-4, 1e-3, 1e-2, 1e-1)
FIT_PER_EPISODE = 150


def _fit_logistic(Ztr, ytr, Zva, yva, epochs=400):
    """Pick L2 on validation balanced accuracy; return model, choice and table."""
    table, best = [], None
    for l2 in L2_GRID:
        m = LogisticRegression(lr=0.5, epochs=epochs, l2=l2).fit(Ztr, ytr, Zva, yva)
        ba = classification_metrics(yva, m.predict(Zva))["balanced_accuracy"]
        table.append({"l2": l2, "val_balanced_accuracy": ba, "val_loss": m.history["val_loss"][-1]})
        if best is None or ba > best[0] + 1e-9:
            best = (ba, l2, m)
    return best[2], best[1], table


def _mlp(Ztr, ytr, Zva, yva, seed=0, epochs=30):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(Ztr.shape[1], 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(),
                        nn.Linear(32, 1))
    w1 = len(ytr) / (2 * ytr.sum())
    w0 = len(ytr) / (2 * (len(ytr) - ytr.sum()))
    Xt, yt = torch.tensor(Ztr, dtype=torch.float32), torch.tensor(ytr, dtype=torch.float32)
    Xv = torch.tensor(Zva, dtype=torch.float32)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    best, best_state, hist = -1, None, []
    for _ in range(epochs):
        net.train()
        for idx in torch.randperm(len(yt), generator=g).split(512):
            logit = net(Xt[idx]).squeeze(1)
            wt = torch.where(yt[idx] == 1, w1, w0)
            loss = nn.functional.binary_cross_entropy_with_logits(logit, yt[idx], weight=wt)
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pv = (net(Xv).squeeze(1) > 0).numpy().astype(int)
        ba = classification_metrics(yva, pv)["balanced_accuracy"]
        hist.append(ba)
        if ba > best:
            best, best_state = ba, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()

    def predict(Z):
        with torch.no_grad():
            return (net(torch.tensor(Z, dtype=torch.float32)).squeeze(1) > 0).numpy().astype(int)
    return predict, hist


def run(d: Data) -> dict:
    st = d.st
    nonterm = st["is_terminal"] == 0
    rows = {p: np.flatnonzero(nonterm & (d.part == i)) for i, p in enumerate(("train", "val", "test"))}
    y = {p: st["strategy"][r].astype(int) for p, r in rows.items()}
    scaler = Standardizer().fit(d.Xk(rows["train"]))
    Z = {p: scaler.transform(d.Xk(r)) for p, r in rows.items()}
    res = {"n": {p: {"states": int(len(r)), "share_improved": float(y[p].mean())} for p, r in rows.items()},
           "fit_per_episode": FIT_PER_EPISODE}
    yt = y["test"]

    # Reference points
    rng = np.random.default_rng(0)
    res["majority"] = classification_metrics(yt, np.zeros_like(yt))
    res["random"] = classification_metrics(yt, (rng.random(len(yt)) < y["train"].mean()).astype(int))

    # Logistic regression on the 13 features
    # Fit on at most FIT_PER_EPISODE states per episode (every episode counts
    # about equally and gradient descent stays fast); evaluate on ALL states.
    fit = {p: np.searchsorted(rows[p], per_episode_sample(d, rows[p], FIT_PER_EPISODE, seed=5 + i))
           for i, p in enumerate(("train", "val"))}
    model, l2, table = _fit_logistic(Z["train"][fit["train"]], y["train"][fit["train"]],
                                     Z["val"][fit["val"]], y["val"][fit["val"]])
    pred = model.predict(Z["test"])
    res["logistic"] = {"chosen_l2": l2, "l2_search": table, "test": classification_metrics(yt, pred),
                       "weights": dict(zip(d.kept, model.w.tolist())), "bias": model.b,
                       "train_balanced_accuracy": classification_metrics(
                           y["train"], model.predict(Z["train"]))["balanced_accuracy"]}
    stage = d.stage[rows["test"]]
    res["logistic"]["by_stage"] = {STAGES[g]: classification_metrics(yt[stage == g], pred[stage == g])
                                   for g in range(3)}
    # Per-episode majority vote: label every test episode by the majority of its states
    ep = st["episode_id"][rows["test"]]
    ue, inv = np.unique(ep, return_inverse=True)
    votes = np.bincount(inv, weights=pred) / np.bincount(inv)
    ep_true = np.bincount(inv, weights=yt) / np.bincount(inv)
    res["logistic"]["episode_vote"] = classification_metrics(ep_true.round().astype(int),
                                                             (votes > 0.5).astype(int))

    # Logistic on 20 PCs of the raw grids (subsample: raw grids are large)
    tr_s = per_episode_sample(d, rows["train"], 30, seed=10)
    va_s = per_episode_sample(d, rows["val"], 30, seed=11)
    te_s = per_episode_sample(d, rows["test"], 30, seed=12)
    pca = PCA(20, method="randomized", power_iters=5, seed=0).fit(
        raw_matrix(d, per_episode_sample(d, rows["train"], 4, seed=2)))
    R = {p: pca.transform(raw_matrix(d, r)) for p, r in (("train", tr_s), ("val", va_s), ("test", te_s))}
    rs = Standardizer().fit(R["train"])
    R = {p: rs.transform(v) for p, v in R.items()}
    ys = {p: st["strategy"][r].astype(int) for p, r in (("train", tr_s), ("val", va_s), ("test", te_s))}
    m_raw, l2_raw, _ = _fit_logistic(R["train"], ys["train"], R["val"], ys["val"])
    res["logistic_raw_pca20"] = {"chosen_l2": l2_raw, "n_train": int(len(tr_s)), "n_test": int(len(te_s)),
                                 "test": classification_metrics(ys["test"], m_raw.predict(R["test"]))}
    # The engineered-feature model on the same subsample, for a fair comparison
    res["logistic_same_subsample"] = classification_metrics(
        ys["test"], model.predict(scaler.transform(d.Xk(te_s))))

    # Small MLP on the 13 features (training on a per-episode subsample for speed)
    mlp_tr = per_episode_sample(d, rows["train"], 150, seed=20)
    predict, hist = _mlp(scaler.transform(d.Xk(mlp_tr)), st["strategy"][mlp_tr].astype(np.float32),
                         Z["val"], y["val"])
    mp = predict(Z["test"])
    res["mlp"] = {"n_train": int(len(mlp_tr)), "val_balanced_accuracy_by_epoch": hist,
                  "test": classification_metrics(yt, mp),
                  "by_stage": {STAGES[g]: classification_metrics(yt[stage == g], mp[stage == g])
                               for g in range(3)}}
    d.save_json("q1_classify.json", res)
    _figures(d, res, model)
    return res


def _figures(d: Data, res, model):
    fig_dir = d.out / "figures"
    # Confusion matrix (test layouts)
    c = res["logistic"]["test"]
    M = np.array([[c["TN"], c["FP"]], [c["FN"], c["TP"]]])
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.3), gridspec_kw={"width_ratios": [1, 1.3]})
    ax = axes[0]
    rowpct = M / M.sum(axis=1, keepdims=True)
    ax.imshow(rowpct, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{M[i, j]:,}\n({100 * rowpct[i, j]:.0f}% of row)", ha="center", va="center",
                    fontsize=8, color="white" if rowpct[i, j] > 0.55 else "black")
    ax.set_xticks([0, 1], ["BaselineB", "ImprovedB"])
    ax.set_yticks([0, 1], ["BaselineB", "ImprovedB"])
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.grid(False)
    ax.set_title("Logistic regression, test layouts")
    # Balanced accuracy comparison
    ax = axes[1]
    items = [("majority class", res["majority"]["balanced_accuracy"]),
             ("random guess", res["random"]["balanced_accuracy"]),
             ("logistic, raw-grid PCs", res["logistic_raw_pca20"]["test"]["balanced_accuracy"]),
             ("logistic, 13 features", res["logistic"]["test"]["balanced_accuracy"]),
             ("MLP, 13 features", res["mlp"]["test"]["balanced_accuracy"])]
    ax.barh(range(len(items)), [v for _, v in items],
            color=["#bbbbbb", "#bbbbbb", "#257de0", "#257de0", "#257de0"])
    for k, (_, v) in enumerate(items):
        ax.text(v + 0.005, k, f"{v:.3f}", va="center", fontsize=8)
    ax.set_yticks(range(len(items)), [n for n, _ in items], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0.4, 1.0)
    ax.axvline(0.5, color="#888888", linestyle="--", linewidth=1)
    ax.set_xlabel("balanced accuracy (test layouts)")
    plots.save(fig, fig_dir / "q1_classifier.png")

    # Weights and accuracy by stage
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    w = model.w
    order = np.argsort(np.abs(w))[::-1]
    ax.barh(range(len(w)), w[order], color=["#f47230" if v > 0 else "#257de0" for v in w[order]])
    ax.set_yticks(range(len(w)), [d.kept[i] for i in order], fontsize=7.5)
    ax.invert_yaxis()
    ax.axvline(0, color="#888888", linewidth=0.8)
    ax.set_xlabel("weight (standardised feature)")
    ax.set_title("Positive = points to ImprovedB", fontsize=9)
    ax = axes[1]
    x = np.arange(3)
    for k, (key, lab, col) in enumerate((("logistic", "logistic", "#257de0"), ("mlp", "MLP", "#1f4e8c"))):
        v = [res[key]["by_stage"][s]["balanced_accuracy"] for s in STAGES]
        ax.bar(x + (k - 0.5) * 0.36, v, width=0.36, color=col, label=lab)
    ax.set_xticks(x, STAGES)
    ax.set_ylim(0.4, 1.0)
    ax.axhline(0.5, color="#888888", linestyle="--", linewidth=1)
    ax.set_ylabel("balanced accuracy")
    ax.set_title("By stage of the episode", fontsize=9)
    ax.legend(fontsize=7.5)
    plots.save(fig, fig_dir / "q1_classifier_weights_stage.png")
