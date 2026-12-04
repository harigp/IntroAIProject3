"""State representations for Project 3.

A state is (ship layout, belief P over open cells, LocatorBot cell x). Only
these three things are used as model inputs. The counters, the strategy, the
episode's length and the LostBot's true cell are metadata and never inputs.

Representation A: raw grid
--------------------------
A (3, H, W) array:
    channel 0  layout     1 = open cell, 0 = blocked
    channel 1  belief     P(LostBot at cell); 0 on blocked cells
    channel 2  position   1 at the LocatorBot's cell, 0 elsewhere
The belief is stored over open cells in index order; ``ship.cells[i]`` gives
the (row, col) of open cell i, so cell i's probability is written to
grid[1, row_i, col_i].

Representation B: engineered features
-------------------------------------
Interpretable numbers computed from the same three inputs (FEATURE_INFO
gives each feature's definition). Distances that involve walking use BFS
shortest-path distance d(., .) through open cells, not straight lines.

Efficiency: the belief only changes when the bot senses, so everything that
depends on the belief alone is computed once per belief snapshot. Features
that also depend on the bot's cell are computed for every cell at once with
one matrix product per layout, e.g. E[d(x, B)] for all x is (P @ D^T)[k, x].
"""
from __future__ import annotations

import numpy as np

# Within this BFS distance of the bot, "nearby" probability mass is counted.
NEARBY_RADIUS = 10
# Relative tolerance for "tied for the highest probability".
TIE_RTOL = 1e-6

# name -> one-line definition (used in the feature table of the report)
FEATURE_INFO = {
    "entropy": "H = -sum_b P(b) log2 P(b), in bits",
    "norm_entropy": "H / log2(n_open): 1 = uniform over the ship, 0 = certain",
    "max_prob": "max_b P(b)",
    "mean_prob": "mean of P over open cells (= 1 / n_open)",
    "std_prob": "standard deviation of P over open cells",
    "n_possible": "number of cells with P(b) > 0",
    "frac_possible": "n_possible / n_open",
    "top5_mass": "sum of the 5 largest P(b)",
    "top10_mass": "sum of the 10 largest P(b)",
    "prob_here": "P(x), probability at the bot's own cell",
    "dist_to_max": "BFS distance from x to the nearest most-probable cell",
    "expected_dist": "E[d(x, B)] = sum_b P(b) d(x, b), BFS distance",
    "mass_nearby": f"sum of P(b) over cells with d(x, b) <= {NEARBY_RADIUS}",
    "dispersion": "sqrt(sum_b P(b) ||b - mu||^2), mu = probability-weighted centre (grid units)",
    "dist_to_centre": "Euclidean distance from x to mu (grid units)",
    "n_open": "number of open cells in the ship",
    "row_norm": "row(x) / (H - 1)",
    "col_norm": "col(x) / (W - 1)",
}
FEATURE_NAMES = tuple(FEATURE_INFO)


# --------------------------------------------------------------------------- #
# Representation A
# --------------------------------------------------------------------------- #
def state_grid(ship, belief: np.ndarray, position: int) -> np.ndarray:
    """(3, H, W) float32 grid for one state."""
    H, W = ship.shape
    g = np.zeros((3, H, W), dtype=np.float32)
    g[0] = ship.grid
    rows, cols = ship.cells[:, 0], ship.cells[:, 1]
    g[1, rows, cols] = belief
    r, c = ship.cells[position]
    g[2, r, c] = 1.0
    return g


def state_grids(ship, beliefs: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """(N, 3, H, W) grids for N states on the same ship.
    ``beliefs`` is (N, n_open), ``positions`` is (N,)."""
    N = len(positions)
    H, W = ship.shape
    g = np.zeros((N, 3, H, W), dtype=np.float32)
    g[:, 0] = ship.grid
    rows, cols = ship.cells[:, 0], ship.cells[:, 1]
    g[:, 1, rows, cols] = beliefs
    pr, pc = ship.cells[positions, 0], ship.cells[positions, 1]
    g[np.arange(N), 2, pr, pc] = 1.0
    return g


# --------------------------------------------------------------------------- #
# Representation B
# --------------------------------------------------------------------------- #
class LayoutGeometry:
    """Per-ship matrices reused by every state on that ship."""

    def __init__(self, ship):
        self.ship = ship
        self.n = ship.n
        self.H, self.W = ship.shape
        self.coords = ship.cells.astype(np.float64)          # (n, 2) row, col
        self.dist = ship.bfs_dist.astype(np.float32)         # (n, n) BFS moves
        self.nearby = (ship.bfs_dist <= NEARBY_RADIUS).astype(np.float32)


def snapshot_features(geo: LayoutGeometry, P: np.ndarray) -> dict:
    """Features of K belief snapshots P (K, n), for every possible bot cell.

    Returns arrays of shape (K,) for belief-only features and (K, n) for
    features that depend on the bot's cell x as well.
    """
    P = np.asarray(P, dtype=np.float64)
    K, n = P.shape
    with np.errstate(divide="ignore", invalid="ignore"):
        logp = np.where(P > 0, np.log2(P), 0.0)
    entropy = -(P * logp).sum(axis=1)
    top = -np.sort(-P, axis=1)
    mu = P @ geo.coords                                   # (K, 2) centre
    sq = ((geo.coords[None, :, :] - mu[:, None, :]) ** 2).sum(axis=2)

    Pf = P.astype(np.float32)
    out = {
        "entropy": entropy,
        "norm_entropy": entropy / np.log2(n),
        "max_prob": top[:, 0],
        "mean_prob": P.mean(axis=1),
        "std_prob": P.std(axis=1),
        "n_possible": (P > 0).sum(axis=1).astype(np.float64),
        "top5_mass": top[:, :5].sum(axis=1),
        "top10_mass": top[:, :10].sum(axis=1),
        "dispersion": np.sqrt((P * sq).sum(axis=1)),
        # (K, n): value for every possible bot cell x
        "expected_dist": (Pf @ geo.dist.T).astype(np.float64),
        "mass_nearby": (Pf @ geo.nearby.T).astype(np.float64),
        "_mu": mu,
    }
    out["frac_possible"] = out["n_possible"] / n
    dist_to_max = np.empty((K, n))
    for k in range(K):
        tied = np.flatnonzero(P[k] >= top[k, 0] * (1.0 - TIE_RTOL))
        dist_to_max[k] = geo.dist[:, tied].min(axis=1)
    out["dist_to_max"] = dist_to_max
    return out


def state_features(geo: LayoutGeometry, P: np.ndarray, belief_rows: np.ndarray,
                   positions: np.ndarray) -> np.ndarray:
    """(N, F) float32 matrix of FEATURE_NAMES for N states on one ship.

    ``P`` holds the ship's belief snapshots (K, n); state i uses snapshot
    ``belief_rows[i]`` and bot cell ``positions[i]``.
    """
    belief_rows = np.asarray(belief_rows)
    positions = np.asarray(positions)
    used, local = np.unique(belief_rows, return_inverse=True)
    snap = snapshot_features(geo, P[used])
    X = np.empty((len(positions), len(FEATURE_NAMES)), dtype=np.float32)
    xy = geo.coords[positions]
    for j, name in enumerate(FEATURE_NAMES):
        if name == "prob_here":
            col = P[belief_rows, positions]
        elif name == "dist_to_centre":
            col = np.sqrt(((xy - snap["_mu"][local]) ** 2).sum(axis=1))
        elif name == "n_open":
            col = np.full(len(positions), geo.n)
        elif name == "row_norm":
            col = xy[:, 0] / (geo.H - 1)
        elif name == "col_norm":
            col = xy[:, 1] / (geo.W - 1)
        else:
            v = snap[name]
            col = v[local, positions] if v.ndim == 2 else v[local]
        X[:, j] = col
    return X


# --------------------------------------------------------------------------- #
# Whole dataset
# --------------------------------------------------------------------------- #
_DATASET_CACHE: dict = {}


def _layout_features(args):
    data_dir, layout_id = args
    from .episodes import EpisodeDataset   # imported here for worker processes
    if data_dir not in _DATASET_CACHE:     # load once per worker process
        _DATASET_CACHE.clear()
        _DATASET_CACHE[data_dir] = EpisodeDataset(data_dir)
    ds = _DATASET_CACHE[data_dir]
    idx = np.flatnonzero(ds.states["layout_id"] == layout_id)
    geo = LayoutGeometry(ds.ship(layout_id))
    X = state_features(geo, ds.layout_beliefs(layout_id),
                       ds.states["belief_row"][idx], ds.states["pos_index"][idx])
    return layout_id, idx, X


def compute_dataset_features(data_dir, processes: int = 1) -> np.ndarray:
    """Engineered features for every state of a dataset, in state order.
    Saved to <data_dir>/features.npz (X, names)."""
    import time
    from multiprocessing import get_context
    from pathlib import Path

    from .episodes import EpisodeDataset

    data_dir = Path(data_dir)
    ds = EpisodeDataset(data_dir)
    layouts = sorted(set(ds.states["layout_id"].tolist()))
    X = np.full((len(ds), len(FEATURE_NAMES)), np.nan, dtype=np.float32)
    jobs = [(str(data_dir), lid) for lid in layouts]
    t0 = time.perf_counter()

    def store(k, result):
        lid, idx, Xl = result
        X[idx] = Xl
        if k % 10 == 0 or k == len(jobs):
            el = time.perf_counter() - t0
            print(f"  features: {k}/{len(jobs)} layouts, {el:.0f}s, "
                  f"ETA {el / k * (len(jobs) - k):.0f}s", flush=True)

    if processes <= 1:
        for k, job in enumerate(jobs, 1):
            store(k, _layout_features(job))
    else:
        with get_context("spawn").Pool(processes) as pool:
            for k, res in enumerate(pool.imap_unordered(_layout_features, jobs), 1):
                store(k, res)
    if np.isnan(X).any():
        raise RuntimeError("some states have no features")
    np.savez_compressed(data_dir / "features.npz", X=X, names=np.array(FEATURE_NAMES))
    return X


def load_features(data_dir):
    """(X, names) saved by ``compute_dataset_features``."""
    from pathlib import Path
    with np.load(Path(data_dir) / "features.npz") as z:
        return z["X"], [str(s) for s in z["names"]]
