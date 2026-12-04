"""Question 1, Parts C and D: PCA and k-means on states of both bots.

Everything is FITTED on training layouts and SHOWN on test layouts, so the
pictures are not tuned to the states they display.

PCA inputs
  * engineered: the 13 kept features, standardised with training statistics;
  * raw: the flattened 3 x 41 x 41 grid. The belief channel is multiplied by
    the ship's number of open cells (a uniform belief becomes 1 everywhere);
    otherwise its values (about 0.001) would be invisible next to the 0/1
    layout channel. Then the data is centred, and the top components are
    found with randomized SVD (d = 5,043).
K-means runs on the standardised engineered features for K = 2..6.
"""
from __future__ import annotations

import numpy as np

from .. import plots
from ..algorithms.kmeans import KMeans, silhouette_score
from ..algorithms.pca import PCA
from ..episodes import STRATEGY_NAMES
from ..features import state_grids
from ..split import Standardizer
from .common import STAGES, Data, per_episode_sample

plt = plots.plt
K_VALUES = (2, 3, 4, 5, 6)


def raw_matrix(d: Data, rows: np.ndarray) -> np.ndarray:
    """Flattened, scaled 3 x 41 x 41 grids for the given states."""
    st = d.st
    H, W = d.ds.grids.shape[1:]
    out = np.empty((len(rows), 3 * H * W), dtype=np.float32)
    lids = st["layout_id"][rows]
    for lid in np.unique(lids):
        m = np.flatnonzero(lids == lid)
        r = rows[m]
        ship = d.ds.ship(int(lid))
        P = d.ds.layout_beliefs(int(lid))[st["belief_row"][r]] * ship.n
        g = state_grids(ship, P, st["pos_index"][r])
        out[m] = g.reshape(len(r), -1)
    return out


def run(d: Data) -> dict:
    st = d.st
    nonterm = st["is_terminal"] == 0
    train = np.flatnonzero(nonterm & (d.part == 0))
    test = np.flatnonzero(nonterm & (d.part == 2))
    res = {}

    # ---------------- PCA on engineered features ----------------
    fit_rows = per_episode_sample(d, train, 60, seed=0)
    show_rows = per_episode_sample(d, test, 30, seed=1)
    scaler = Standardizer().fit(d.Xk(fit_rows))
    Zfit, Zshow = scaler.transform(d.Xk(fit_rows)), scaler.transform(d.Xk(show_rows))
    pca_f = PCA(len(d.kept), method="eigh").fit(Zfit)
    Pshow = pca_f.transform(Zshow)
    res["pca_features"] = {
        "n_fit": int(len(fit_rows)), "n_show": int(len(show_rows)),
        "eigenvalues": pca_f.explained_variance_.tolist(),
        "explained_ratio": pca_f.explained_variance_ratio_.tolist(),
        "loadings_pc1": dict(zip(d.kept, pca_f.components_[0].tolist())),
        "loadings_pc2": dict(zip(d.kept, pca_f.components_[1].tolist())),
        "pc_means_by_bot": {s: Pshow[st["strategy"][show_rows] == k, :2].mean(axis=0).tolist()
                            for k, s in enumerate(STRATEGY_NAMES)},
    }

    # ---------------- PCA on raw grids ----------------
    raw_fit = per_episode_sample(d, train, 4, seed=2)
    raw_show = per_episode_sample(d, test, 4, seed=3)
    Rfit = raw_matrix(d, raw_fit)
    pca_r = PCA(20, method="randomized", power_iters=5, seed=0).fit(Rfit)
    del Rfit
    Rshow = pca_r.transform(raw_matrix(d, raw_show))
    res["pca_raw"] = {"n_fit": int(len(raw_fit)), "n_show": int(len(raw_show)), "dims": 3 * 41 * 41,
                      "explained_ratio": pca_r.explained_variance_ratio_.tolist(),
                      "pc_means_by_bot": {s: Rshow[st["strategy"][raw_show] == k, :2].mean(axis=0).tolist()
                                          for k, s in enumerate(STRATEGY_NAMES)}}
    channel_var = []
    H = W = 41
    for c in range(3):
        comp = pca_r.components_[:2, c * H * W:(c + 1) * H * W]
        channel_var.append((comp ** 2).sum(axis=1).tolist())
    res["pca_raw"]["pc_weight_by_channel"] = {"layout": channel_var[0], "belief": channel_var[1],
                                              "position": channel_var[2]}

    # ---------------- K-means ----------------
    rng = np.random.default_rng(4)
    km_rows = np.sort(rng.choice(fit_rows, size=min(40_000, len(fit_rows)), replace=False))
    Zkm = scaler.transform(d.Xk(km_rows))
    sil_idx = rng.choice(len(km_rows), size=3000, replace=False)
    lab = st["strategy"][km_rows]
    stage = d.stage[km_rows]
    res["kmeans"] = {"n": int(len(km_rows)), "share_improved_in_sample": float(lab.mean()),
                     "by_k": {}}
    models = {}
    for k in K_VALUES:
        km = KMeans(k, n_init=10, max_iter=300, seed=k).fit(Zkm)
        models[k] = km
        L = km.labels_
        comp = []
        for c in range(k):
            m = L == c
            comp.append({"size": int(m.sum()), "share_improved": float(lab[m].mean()),
                         "share_stage": [float((stage[m] == g).mean()) for g in range(3)],
                         "centre_original_units": dict(zip(
                             d.kept, (km.centres_[c] * scaler.std + scaler.mean).tolist()))})
        purity = sum(max(lab[L == c].sum(), (L == c).sum() - lab[L == c].sum()) for c in range(k)) / len(L)
        stage_purity = sum(np.bincount(stage[L == c], minlength=3).max() for c in range(k)) / len(L)
        res["kmeans"]["by_k"][str(k)] = {
            "inertia": km.inertia_, "iterations": km.n_iter_,
            "silhouette": silhouette_score(Zkm[sil_idx], L[sil_idx]),
            "purity_strategy": float(purity), "purity_stage": float(stage_purity),
            "clusters": comp}
    # Purity of a random labelling with the same class shares, for reference
    res["kmeans"]["purity_if_random"] = float(max(lab.mean(), 1 - lab.mean()))
    res["kmeans"]["stage_purity_if_random"] = float(np.bincount(stage, minlength=3).max() / len(stage))
    d.save_json("q1_unsupervised.json", res)
    _figures(d, res, pca_f, Pshow, show_rows, pca_r, Rshow, raw_show, models, Zkm, km_rows)
    return res


def _figures(d, res, pca_f, Pshow, show_rows, pca_r, Rshow, raw_show, models, Zkm, km_rows):
    fig_dir = d.out / "figures"
    C, L = plots.STRATEGY_COLORS, plots.STRATEGY_LABELS
    st = d.st

    # Explained variance (features and raw)
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.0))
    for ax, ratios, title in ((axes[0], pca_f.explained_variance_ratio_, "Engineered features (13)"),
                              (axes[1], pca_r.explained_variance_ratio_, "Raw grids (5,043 values; top 20)")):
        x = np.arange(1, len(ratios) + 1)
        ax.bar(x, ratios, color="#257de0", alpha=0.8, label="each component")
        ax.plot(x, np.cumsum(ratios), color="#222222", marker="o", markersize=3, label="cumulative")
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("principal component")
        ax.set_ylabel("share of total variance")
        ax.set_title(title)
        ax.legend(fontsize=7.5, loc="center right")
    plots.save(fig, fig_dir / "pca_explained_variance.png")

    # PC1-PC2 scatter, both representations (test layouts)
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.8))
    for ax, P, rows, title in ((axes[0], Pshow, show_rows, "Engineered features"),
                               (axes[1], Rshow, raw_show, "Raw grids")):
        lab = st["strategy"][rows]
        order = np.random.default_rng(0).permutation(len(rows))   # no colour drawn on top
        ax.scatter(P[order, 0], P[order, 1], s=3, alpha=0.35, edgecolors="none",
                   c=[C[STRATEGY_NAMES[k]] for k in lab[order]])
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.set_title(f"{title} (test layouts)")
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=C[s], label=L[s]) for s in STRATEGY_NAMES]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, -0.04))
    plots.save(fig, fig_dir / "pca_scatter.png")

    # PC1 / PC2 loadings for the engineered features
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2), sharey=True)
    for ax, j in zip(axes, (0, 1)):
        v = pca_f.components_[j]
        ax.barh(range(len(v)), v, color=["#c8372d" if x > 0 else "#1f5fae" for x in v])
        ax.set_yticks(range(len(v)), d.kept, fontsize=7.5)
        ax.invert_yaxis()
        ax.axvline(0, color="#888888", linewidth=0.8)
        ax.set_title(f"PC{j + 1} loadings ({100 * pca_f.explained_variance_ratio_[j]:.0f}% of variance)")
    plots.save(fig, fig_dir / "pca_loadings.png")

    # K-means: inertia and silhouette
    ks = list(models)
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.8))
    axes[0].plot(ks, [models[k].inertia_ for k in ks], marker="o", color="#222222")
    axes[0].set_xlabel("K")
    axes[0].set_ylabel("within-cluster sum of squares")
    axes[1].plot(ks, [res["kmeans"]["by_k"][str(k)]["silhouette"] for k in ks], marker="o", color="#222222")
    axes[1].set_xlabel("K")
    axes[1].set_ylabel("silhouette score")
    for ax in axes:
        ax.set_xticks(ks)
    plots.save(fig, fig_dir / "kmeans_k_selection.png")

    # Cluster composition for K = 2 and K = 4: by bot and by stage
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 5.6), layout="constrained")
    stage_colors = ["#bfd7f2", "#5b9bd5", "#1f4e8c"]
    for col, k in enumerate((2, 4)):
        cl = res["kmeans"]["by_k"][str(k)]["clusters"]
        x = np.arange(k)
        share = np.array([c["share_improved"] for c in cl])
        ax = axes[0, col]
        ax.bar(x, 1 - share, color=C["baseline_b"], label=L["baseline_b"], width=0.6)
        ax.bar(x, share, bottom=1 - share, color=C["improved_b"], label=L["improved_b"], width=0.6)
        ax.set_xticks(x, [f"cluster {c + 1}\n(n={cl[c]['size']:,})" for c in range(k)], fontsize=7)
        ax.set_title(f"K = {k}: which bot made the states", fontsize=9)
        ax.set_ylim(0, 1)
        ax.grid(False)
        ax = axes[1, col]
        bottom = np.zeros(k)
        for g in range(3):
            v = np.array([c["share_stage"][g] for c in cl])
            ax.bar(x, v, bottom=bottom, color=stage_colors[g], label=STAGES[g], width=0.6)
            bottom += v
        ax.set_xticks(x, [f"cluster {c + 1}" for c in range(k)], fontsize=7)
        ax.set_title(f"K = {k}: stage of the search", fontsize=9)
        ax.set_ylim(0, 1)
        ax.grid(False)
    axes[0, 1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1))
    axes[1, 1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1), title="stage", title_fontsize=7)
    plots.save(fig, fig_dir / "kmeans_composition.png")
