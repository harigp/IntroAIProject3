"""Question 1, Part A: are whole episodes of the two bots meaningfully different?

Uses all 1,500 paired scenarios (every layout; no model is fitted, so no
train/test split is needed). For each scenario j the paired difference is

    diff_j = metric(BaselineB, j) - metric(ImprovedB, j)     (> 0: ours is lower)

Its mean gets a 95 % confidence interval from a bootstrap that resamples whole
layouts, and an exact sign test checks whether one bot wins more pairs than
chance would allow.
"""
from __future__ import annotations

import numpy as np

from .. import plots
from ..algorithms.metrics import layout_bootstrap, sign_test
from ..episodes import STRATEGY_NAMES
from .common import Data

plt = plots.plt
METRICS = {"total_moves": "moves", "total_senses": "detector readings",
           "total_actions": "total actions", "cost_original": "Project 2 cost (moves + 0.5 x readings)"}


def _paired(d: Data):
    eps = d.ds.episodes
    by = {}
    for e in eps:
        by.setdefault(int(e["pair_id"]), {})[e["strategy"]] = e
    pids = sorted(by)
    get = lambda s, k: np.array([float(by[p][s][k]) for p in pids])  # noqa: E731
    layout = np.array([int(by[p]["baseline_b"]["layout_id"]) for p in pids])
    return by, pids, get, layout


def run(d: Data) -> dict:
    by, pids, get, layout = _paired(d)
    res = {"n_pairs": len(pids), "summary": {}, "paired": {}}
    for s in STRATEGY_NAMES:
        found = get(s, "found")
        res["summary"][s] = {"success_rate": float(found.mean()),
                             "capped": int(get(s, "capped").sum())}
        for k in METRICS:
            v = get(s, k)
            q = np.percentile(v, [5, 25, 50, 75, 95])
            res["summary"][s][k] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)),
                                    "min": float(v.min()), "p5": q[0], "p25": q[1],
                                    "median": q[2], "p75": q[3], "p95": q[4], "max": float(v.max())}
    for k in METRICS:
        b, i = get("baseline_b", k), get("improved_b", k)
        diff = b - i
        est, lo, hi = layout_bootstrap(diff, layout, B=10_000, seed=1)
        red, rlo, rhi = _ratio_ci(b, i, layout)
        wins_i, wins_b = int((diff > 0).sum()), int((diff < 0).sum())
        res["paired"][k] = {"mean_diff": est, "ci_low": lo, "ci_high": hi,
                            "median_diff": float(np.median(diff)),
                            "pct_reduction_of_means": red, "pct_ci_low": rlo, "pct_ci_high": rhi,
                            "improved_lower": wins_i, "baseline_lower": wins_b,
                            "ties": int((diff == 0).sum()),
                            "sign_test_p": sign_test(wins_i, wins_b)}

    # Where does the baseline do better?
    bm, im = get("baseline_b", "total_moves"), get("improved_b", "total_moves")
    dist = get("baseline_b", "start_lost_bfs")
    base_wins = bm < im
    res["baseline_fewer_moves"] = {
        "count": int(base_wins.sum()),
        "mean_start_lost_bfs_when_baseline_wins": float(dist[base_wins].mean()) if base_wins.any() else None,
        "mean_start_lost_bfs_otherwise": float(dist[~base_wins].mean()),
        "mean_moves_baseline_when_it_wins": float(bm[base_wins].mean()) if base_wins.any() else None,
        "mean_moves_improved_when_baseline_wins": float(im[base_wins].mean()) if base_wins.any() else None,
        "median_start_lost_bfs_all": float(np.median(dist)),
    }
    # Short-distance scenarios: is our advantage smaller there?
    q = np.quantile(dist, [1 / 3, 2 / 3])
    bands = np.digitize(dist, q)
    res["by_start_distance"] = []
    for g, name in enumerate(("near", "middle", "far")):
        m = bands == g
        res["by_start_distance"].append({
            "band": name, "pairs": int(m.sum()), "bfs_range": [float(dist[m].min()), float(dist[m].max())],
            "baseline_mean_moves": float(bm[m].mean()), "improved_mean_moves": float(im[m].mean()),
            "baseline_fewer_moves": int((bm[m] < im[m]).sum())})
    d.save_json("q1_episodes.json", res)
    _figures(d, get)
    return res


def _ratio_ci(b, i, layout, B=10_000, seed=2):
    """% reduction of the mean, 100 (1 - mean(i)/mean(b)), with a layout bootstrap CI."""
    groups = [np.flatnonzero(layout == g) for g in np.unique(layout)]
    rng = np.random.default_rng(seed)
    est = np.empty(B)
    for k in range(B):
        idx = np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))])
        est[k] = 100 * (1 - i[idx].mean() / b[idx].mean())
    return 100 * (1 - i.mean() / b.mean()), float(np.quantile(est, 0.025)), float(np.quantile(est, 0.975))


def _figures(d: Data, get) -> None:
    fig_dir = d.out / "figures"
    C, L = plots.STRATEGY_COLORS, plots.STRATEGY_LABELS
    short = {"baseline_b": "BaselineB", "improved_b": "ImprovedB"}

    # Box plots: moves and readings
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 3.0))
    for ax, k in zip(axes, ("total_moves", "total_senses", "total_actions")):
        data = [get(s, k) for s in STRATEGY_NAMES]
        bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=True,
                        flierprops={"markersize": 2, "alpha": 0.4},
                        medianprops={"color": "black", "linewidth": 1.5})
        for patch, s in zip(bp["boxes"], STRATEGY_NAMES):
            patch.set_facecolor(C[s])
            patch.set_alpha(0.55)
        ax.set_xticks([1, 2], [short[s] for s in STRATEGY_NAMES])
        ax.set_title(METRICS[k].split(" (")[0])
        ax.set_yscale("log")
    axes[0].set_ylabel("per episode (log scale)")
    fig.suptitle("Episode totals, 1,500 paired scenarios per bot", fontsize=10)
    plots.save(fig, fig_dir / "q1_boxplots.png")

    # Paired scatter + distribution of paired differences
    b, i = get("baseline_b", "total_moves"), get("improved_b", "total_moves")
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4))
    ax = axes[0]
    ax.scatter(b, i, s=6, alpha=0.35, color="#444444", edgecolors="none")
    lim = [1, max(b.max(), i.max()) * 1.2]
    ax.plot(lim, lim, color="#888888", linewidth=1, linestyle="--", label="equal moves")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("BaselineB moves")
    ax.set_ylabel("ImprovedB moves")
    ax.set_title("Each dot is one scenario\n(below the line: ours used fewer moves)")
    ax.legend(fontsize=8, loc="upper left")
    ax = axes[1]
    diff = b - i
    ax.hist(diff, bins=60, color="#555555", alpha=0.8)
    ax.axvline(0, color="#c8372d", linewidth=1.5)
    ax.set_xlabel("BaselineB moves − ImprovedB moves")
    ax.set_ylabel("scenarios")
    ax.set_title(f"Paired differences (mean {diff.mean():.0f}, median {np.median(diff):.0f})")
    plots.save(fig, fig_dir / "q1_paired_moves.png")

    # CDFs
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.0))
    for ax, k in zip(axes, ("total_moves", "total_senses")):
        for s in STRATEGY_NAMES:
            v = np.sort(get(s, k))
            ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=C[s], label=L[s])
        ax.set_xlabel(METRICS[k])
        ax.set_ylabel("fraction of episodes ≤ x")
        ax.legend(fontsize=7.5, loc="lower right")
    axes[0].set_xscale("log")
    fig.suptitle("Cumulative distributions", fontsize=10)
    plots.save(fig, fig_dir / "q1_cdf.png")
