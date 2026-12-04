"""Question 1, Part B: do individual states of the two bots differ in structure?

Non-terminal states only (the terminal "found" state is identical for both).
Because the baseline produces about 3x more states, every comparison is made
four ways:
  1. all states;
  2. balanced: the same number of random states from each bot;
  3. per episode: at most K states from every episode, so each episode counts
     about equally;
  4. by stage: per-episode sample split into early / middle / late thirds of
     each episode (t / T). Progress uses the episode's final length, so it is
     used only to GROUP states here, never as a model input.
Effect size: Cohen's d = (mean_ours - mean_baseline) / pooled std;
|d| of about 0.2 is small, 0.5 medium, 0.8 large.
"""
from __future__ import annotations

import numpy as np

from .. import plots
from ..algorithms.metrics import cohens_d
from ..episodes import STRATEGY_NAMES
from ..feature_report import correlation_matrix
from .common import STAGES, Data, per_episode_sample

plt = plots.plt
COMPARE = ["entropy", "max_prob", "n_possible", "top10_mass", "expected_dist", "dist_to_max",
           "dispersion", "prob_here", "mass_nearby", "dist_to_centre"]
PER_EPISODE = 60
BALANCED = 150_000


def _col(d: Data, name, rows):
    return d.X[rows, d.names.index(name)].astype(np.float64)


def _compare(d: Data, rows) -> dict:
    lab = d.st["strategy"][rows]
    out = {}
    for f in COMPARE:
        b = _col(d, f, rows[lab == 0])
        i = _col(d, f, rows[lab == 1])
        out[f] = {"mean_baseline": float(b.mean()), "mean_improved": float(i.mean()),
                  "median_baseline": float(np.median(b)), "median_improved": float(np.median(i)),
                  "cohens_d": cohens_d(i, b)}
    out["_n"] = {"baseline": int((lab == 0).sum()), "improved": int((lab == 1).sum())}
    return out


def run(d: Data) -> dict:
    st = d.st
    nonterm = np.flatnonzero(st["is_terminal"] == 0)
    rng = np.random.default_rng(0)
    lab = st["strategy"][nonterm]
    balanced = np.sort(np.concatenate([rng.choice(nonterm[lab == k], BALANCED, replace=False)
                                       for k in (0, 1)]))
    per_ep = per_episode_sample(d, nonterm, PER_EPISODE, seed=0)
    res = {"all_states": _compare(d, nonterm), "balanced": _compare(d, balanced),
           "per_episode": _compare(d, per_ep), "by_stage": {},
           "per_episode_k": PER_EPISODE, "balanced_n": BALANCED}
    for g, name in enumerate(STAGES):
        res["by_stage"][name] = _compare(d, per_ep[d.stage[per_ep] == g])
    cols = [d.names.index(n) for n in d.kept]
    lab = st["strategy"][per_ep]
    R = [correlation_matrix(d.X[per_ep[lab == k]][:, cols]) for k in (0, 1)]
    diff = np.abs(R[1] - R[0])
    iu = np.triu_indices(len(cols), 1)
    order = np.argsort(diff[iu])[::-1][:6]
    res["correlation_differences"] = [
        {"pair": [d.kept[iu[0][k]], d.kept[iu[1][k]]], "r_baseline": float(R[0][iu][k]),
         "r_improved": float(R[1][iu][k])} for k in order]
    d.save_json("q1_states.json", res)
    _figures(d, per_ep)
    return res


def _figures(d: Data, rows) -> None:
    fig_dir = d.out / "figures"
    C, L = plots.STRATEGY_COLORS, plots.STRATEGY_LABELS
    lab = d.st["strategy"][rows]

    show = ["entropy", "max_prob", "n_possible", "expected_dist", "dist_to_max", "dispersion"]
    fig, axes = plt.subplots(2, 3, figsize=(8.2, 5.2), layout="constrained")
    for ax, f in zip(axes.flat, show):
        vals = [_col(d, f, rows[lab == k]) for k in (0, 1)]
        lo, hi = np.percentile(np.concatenate(vals), [0.5, 99.5])
        bins = np.linspace(lo, hi, 45)
        for k, s in enumerate(STRATEGY_NAMES):
            ax.hist(np.clip(vals[k], lo, hi), bins=bins, density=True, histtype="step",
                    linewidth=1.8, color=C[s], label=L[s])
        ax.set_title(f)
        ax.set_yticks([])
    axes[0, 0].legend(fontsize=7, loc="upper left")
    fig.suptitle(f"Feature distributions of individual states (≤ {PER_EPISODE} random "
                 "states per episode, non-terminal)", fontsize=10)
    plots.save(fig, fig_dir / "q1_state_histograms.png")

    # Stage-matched box plots
    show = ["entropy", "max_prob", "expected_dist"]
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 3.4), layout="constrained")
    for ax, f in zip(axes, show):
        data, pos, colors = [], [], []
        for g in range(3):
            for k, s in enumerate(STRATEGY_NAMES):
                m = (d.stage[rows] == g) & (lab == k)
                data.append(_col(d, f, rows[m]))
                pos.append(g * 3 + k)
                colors.append(C[s])
        bp = ax.boxplot(data, positions=pos, widths=0.8, patch_artist=True, showfliers=False,
                        medianprops={"color": "black", "linewidth": 1.3})
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.55)
        ax.set_xticks([0.5, 3.5, 6.5], STAGES)
        ax.set_title(f)
        if f == "max_prob":
            ax.set_yscale("log")
    handles = [plt.Rectangle((0, 0), 1, 1, color=C[s], alpha=0.55, label=L[s]) for s in STRATEGY_NAMES]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle("Same features, compared at matching stages of the search", fontsize=10)
    plots.save(fig, fig_dir / "q1_stage_boxplots.png")

    # Correlation matrices per bot
    cols = [d.names.index(n) for n in d.kept]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.0), layout="constrained")
    for ax, (k, s) in zip(axes, enumerate(STRATEGY_NAMES)):
        R = correlation_matrix(d.X[rows[lab == k]][:, cols])
        im = ax.imshow(R, cmap=plots.DIVERGING, vmin=-1, vmax=1)
        ax.set_xticks(range(len(cols)), d.kept, rotation=70, ha="right", fontsize=6.5)
        ax.set_yticks(range(len(cols)), d.kept if k == 0 else [], fontsize=6.5)
        ax.grid(False)
        ax.set_title(L[s])
    fig.colorbar(im, ax=axes, shrink=0.7, label="Pearson r")
    plots.save(fig, fig_dir / "q1_correlation_by_bot.png")
