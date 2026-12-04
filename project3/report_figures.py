"""Descriptive figures for the report (dataset and state representation).

These figures only *show* the data. The formal Question 1 comparison
(paired differences, confidence intervals) is a separate analysis.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from . import plots
from .config import PROJECT2_RESULTS, RESULTS_DIR
from .episodes import STRATEGY_NAMES, EpisodeDataset
from .features import state_grid

plt = plots.plt
WALL = "#3a3a3a"
PATH = "#f47230"


def _belief_image(ship, p):
    """RGBA-ready array: belief / max on open cells, NaN on walls."""
    img = np.full(ship.shape, np.nan)
    img[ship.cells[:, 0], ship.cells[:, 1]] = p / p.max()
    return img


def _draw_state(ax, ship, p, path_cells, pos, lost, title):
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad(WALL)
    im = ax.imshow(_belief_image(ship, p), cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
    if len(path_cells) > 1:
        rc = ship.cells[path_cells]
        ax.plot(rc[:, 1], rc[:, 0], color=PATH, linewidth=1.4)
    sr, sc = ship.cells[path_cells[0]]
    ax.plot(sc, sr, "o", color=PATH, markersize=6, markeredgecolor="white")
    r, c = ship.cells[pos]
    ax.plot(c, r, "s", color="black", markersize=6, markeredgecolor="white")
    lr, lc = ship.cells[lost]
    ax.plot(lc, lr, "*", color="#d62728", markersize=11, markeredgecolor="white")
    ax.set_title(title, fontsize=8.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    return im


def _typical_pair(ds) -> int:
    """Pair whose two episodes are both close to their bot's median move count."""
    eps = ds.episodes
    by_pair: dict = {}
    for e in eps:
        by_pair.setdefault(int(e["pair_id"]), {})[e["strategy"]] = int(e["total_moves"])
    med = {s: np.median([int(e["total_moves"]) for e in eps if e["strategy"] == s])
           for s in STRATEGY_NAMES}
    score = {pid: sum(abs(m[s] - med[s]) / med[s] for s in STRATEGY_NAMES)
             for pid, m in by_pair.items()}
    return min(score, key=score.get)


def figure_paired_states(ds, out: Path) -> dict:
    pid = _typical_pair(ds)
    st = ds.states
    fig, axes = plt.subplots(2, 3, figsize=(8.2, 6.2), layout="constrained")
    info = {}
    for row, (label, name) in enumerate(zip(range(2), STRATEGY_NAMES)):
        e = next(x for x in ds.episodes if int(x["pair_id"]) == pid and x["strategy"] == name)
        lid = int(e["layout_id"])
        ship = ds.ship(lid)
        idx = np.flatnonzero(st["episode_id"] == int(e["episode_id"]))
        T = len(idx) - 1
        picks = [T // 3, (2 * T) // 3, T - 1]      # the last pick is just before FOUND
        stage = ["1/3 of the search", "2/3 of the search", "just before FOUND"]
        for col, t in enumerate(picks):
            s = idx[t]
            path = st["pos_index"][idx[: t + 1]]
            # keep only the cells where the bot moved, so the line follows its walk
            path = path[np.r_[True, path[1:] != path[:-1]]]
            title = (f"{stage[col]}\nmove {st['moves_before'][s]}/{e['total_moves']}, "
                     f"reading {st['senses_before'][s]}/{e['total_senses']}")
            im = _draw_state(axes[row, col], ship, ds.belief(s), path,
                             int(st["pos_index"][s]), int(e["lostbot_index"]), title)
        axes[row, 0].set_ylabel(plots.STRATEGY_LABELS[name], fontsize=9)
        info[name] = {"episode_id": int(e["episode_id"]), "moves": int(e["total_moves"]),
                      "senses": int(e["total_senses"])}
    fig.colorbar(im, ax=axes, shrink=0.6, label="P(cell) / max P")
    handles = [
        plt.Line2D([], [], color=PATH, linewidth=1.4, label="path walked"),
        plt.Line2D([], [], marker="o", color=PATH, linestyle="", label="start"),
        plt.Line2D([], [], marker="s", color="black", linestyle="", label="LocatorBot"),
        plt.Line2D([], [], marker="*", color="#d62728", markersize=10, linestyle="",
                   label="LostBot (hidden from the bot)"),
        plt.Line2D([], [], marker="s", color=WALL, linestyle="", label="blocked cell"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=8)
    fig.suptitle(f"One scenario (layout {e['layout_id']}): both bots at matching points "
                 "of their searches", fontsize=10)
    plots.save(fig, out / "example_paired_states.png")
    info["pair_id"] = pid
    info["layout_id"] = int(e["layout_id"])
    return info


def figure_channels(ds, out: Path) -> dict:
    """The three channels of Representation A for one ImprovedB state."""
    pid = _typical_pair(ds)
    e = next(x for x in ds.episodes if int(x["pair_id"]) == pid and x["strategy"] == "improved_b")
    st = ds.states
    idx = np.flatnonzero(st["episode_id"] == int(e["episode_id"]))
    s = idx[len(idx) // 3]
    ship = ds.ship(int(e["layout_id"]))
    g = state_grid(ship, ds.belief(s), int(st["pos_index"][s]))
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 3.0))
    titles = ["Channel 0: layout\n(1 = open, 0 = blocked)",
              "Channel 1: belief P(cell)\n(0 on blocked cells)",
              "Channel 2: LocatorBot\n(1 at its cell, 0 elsewhere)"]
    cmaps = ["Greys_r", "Blues", "Greys"]   # channel 0: open = white, blocked = black
    for k, ax in enumerate(axes):
        im = ax.imshow(g[k], cmap=cmaps[k], interpolation="nearest",
                       vmin=0, vmax=g[k].max() if k == 1 else 1)
        if k == 2:   # one pixel is hard to see: circle it
            r, c = ship.cells[int(st["pos_index"][s])]
            ax.plot(c, r, "o", markersize=12, markerfacecolor="none",
                    markeredgecolor=PATH, markeredgewidth=1.6)
        ax.set_title(titles[k], fontsize=8.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#888888")
        if k == 1:
            fig.colorbar(im, ax=ax, shrink=0.75, format="%.4f")
    fig.suptitle("Representation A: one state as a 3 × 41 × 41 array", fontsize=10)
    plots.save(fig, out / "representation_channels.png")
    return {"state": int(s), "max_prob": float(g[1].max())}


def figure_episode_lengths(ds, out: Path) -> None:
    eps = ds.episodes
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.1))
    for ax, key, xlabel in ((axes[0], "total_moves", "moves per episode"),
                            (axes[1], "total_senses", "detector readings per episode")):
        vals = {s: np.array([int(e[key]) for e in eps if e["strategy"] == s])
                for s in STRATEGY_NAMES}
        hi = max(v.max() for v in vals.values())
        bins = np.linspace(0, hi, 40)
        for s in STRATEGY_NAMES:
            ax.hist(vals[s], bins=bins, histtype="step", linewidth=2,
                    color=plots.STRATEGY_COLORS[s],
                    label=f"{plots.STRATEGY_LABELS[s]} (median {np.median(vals[s]):.0f})")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("episodes")
        ax.legend(fontsize=7.5)
    fig.suptitle("Final dataset: 1,500 paired episodes per bot (descriptive only)", fontsize=10)
    plots.save(fig, out / "episode_length_distribution.png")


def run(data_dir) -> dict:
    ds = EpisodeDataset(data_dir)
    out = RESULTS_DIR / ds.config.name / "figures"
    out.mkdir(parents=True, exist_ok=True)
    # Project 2's alpha sweep (a copy kept in project2_results/), for the background section.
    shutil.copyfile(PROJECT2_RESULTS / "figures" / "fig2_type_b_cost_vs_alpha.png",
                    out / "project2_type_b_cost_vs_alpha.png")
    info = {"paired_states": figure_paired_states(ds, out),
            "channels": figure_channels(ds, out)}
    figure_episode_lengths(ds, out)
    info["out_dir"] = str(out)
    return info
