"""Tests for Project 3 state representations, features, splitting and scaling."""
import unittest

import numpy as np

from project3.features import (FEATURE_NAMES, NEARBY_RADIUS, LayoutGeometry, state_features,
                               state_grid, state_grids)
from project3.split import PARTS, Standardizer, layout_split, part_masks
from where_is_it.ship import Ship, generate_ship

ASCII = """
#######
#..#..#
#.....#
#.#.#.#
#.....#
#######
"""


def brute_features(ship, p, x):
    """Slow, obvious versions of every feature, for comparison."""
    n = ship.n
    d = ship.bfs_dist
    nz = p[p > 0]
    H = -(nz * np.log2(nz)).sum()
    top = np.sort(p)[::-1]
    mu = (p[:, None] * ship.cells).sum(axis=0)
    tied = [b for b in range(n) if p[b] >= p.max() * (1 - 1e-6)]
    Hs, Ws = ship.shape
    return {
        "entropy": H, "norm_entropy": H / np.log2(n), "max_prob": p.max(),
        "mean_prob": p.mean(), "std_prob": p.std(), "n_possible": (p > 0).sum(),
        "frac_possible": (p > 0).sum() / n, "top5_mass": top[:5].sum(),
        "top10_mass": top[:10].sum(), "prob_here": p[x],
        "dist_to_max": min(d[x, b] for b in tied),
        "expected_dist": sum(p[b] * d[x, b] for b in range(n)),
        "mass_nearby": sum(p[b] for b in range(n) if d[x, b] <= NEARBY_RADIUS),
        "dispersion": np.sqrt(sum(p[b] * ((ship.cells[b] - mu) ** 2).sum() for b in range(n))),
        "dist_to_centre": np.sqrt(((ship.cells[x] - mu) ** 2).sum()),
        "n_open": n, "row_norm": ship.cells[x, 0] / (Hs - 1),
        "col_norm": ship.cells[x, 1] / (Ws - 1),
    }


class TestGrid(unittest.TestCase):
    def test_grid_channels(self):
        ship = Ship.from_ascii(ASCII)
        p = np.arange(1, ship.n + 1, dtype=np.float64)
        p /= p.sum()
        g = state_grid(ship, p, 4)
        self.assertEqual(g.shape, (3, 6, 7))
        np.testing.assert_array_equal(g[0], ship.grid.astype(np.float32))
        for i, (r, c) in enumerate(ship.cells):       # probability mapping
            self.assertAlmostEqual(g[1, r, c], p[i], places=6)
        self.assertEqual(g[1][~ship.grid].sum(), 0.0)  # walls carry no probability
        self.assertAlmostEqual(float(g[1].sum()), 1.0, places=5)
        self.assertEqual(g[2].sum(), 1.0)              # exactly one bot cell
        self.assertEqual(g[2][tuple(ship.cells[4])], 1.0)

    def test_batch_matches_single(self):
        ship = Ship.from_ascii(ASCII)
        rng = np.random.default_rng(0)
        P = rng.dirichlet(np.ones(ship.n), size=4)
        pos = np.array([0, 3, 7, ship.n - 1])
        G = state_grids(ship, P, pos)
        for k in range(4):
            np.testing.assert_array_equal(G[k], state_grid(ship, P[k], pos[k]))


class TestFeatures(unittest.TestCase):
    def check(self, ship, P, rows, pos):
        X = state_features(LayoutGeometry(ship), P, rows, pos)
        self.assertEqual(X.shape, (len(pos), len(FEATURE_NAMES)))
        for i in range(len(pos)):
            want = brute_features(ship, P[rows[i]], pos[i])
            for j, name in enumerate(FEATURE_NAMES):
                self.assertAlmostEqual(float(X[i, j]), float(want[name]), places=3,
                                       msg=f"{name} state {i}")

    def test_against_brute_force(self):
        ship = generate_ship(11, np.random.default_rng(5))
        rng = np.random.default_rng(1)
        P = rng.dirichlet(np.ones(ship.n) * 0.3, size=3)
        P[1, rng.choice(ship.n, 10, replace=False)] = 0      # some ruled-out cells
        P[1] /= P[1].sum()
        rows = np.array([0, 0, 1, 2, 1])
        pos = rng.choice(ship.n, size=5)
        self.check(ship, P, rows, pos)

    def test_uniform_and_certain(self):
        ship = Ship.from_ascii(ASCII)
        n = ship.n
        P = np.vstack([np.full(n, 1 / n), np.eye(n)[3]])
        X = state_features(LayoutGeometry(ship), P, np.array([0, 1]), np.array([3, 3]))
        f = dict(zip(FEATURE_NAMES, X.T))
        self.assertAlmostEqual(f["entropy"][0], np.log2(n), places=5)
        self.assertAlmostEqual(f["norm_entropy"][0], 1.0, places=5)
        self.assertEqual(f["entropy"][1], 0.0)
        self.assertEqual(f["max_prob"][1], 1.0)
        self.assertEqual(f["dist_to_max"][1], 0.0)       # bot is on the certain cell
        self.assertEqual(f["prob_here"][1], 1.0)
        self.assertEqual(f["dispersion"][1], 0.0)
        self.assertEqual(f["n_possible"][1], 1.0)
        self.assertEqual(f["dist_to_max"][0], 0.0)       # every cell is tied at the start

    def test_bfs_not_straight_line(self):
        # Two cells 2 apart in a straight line, but a wall forces a 6-move walk.
        ship = Ship.from_ascii("""
        .#.
        .#.
        ...
        """)
        a, b = ship.index_of((0, 0)), ship.index_of((0, 2))
        P = np.eye(ship.n)[b][None, :]
        X = state_features(LayoutGeometry(ship), P, np.array([0]), np.array([a]))
        f = dict(zip(FEATURE_NAMES, X[0]))
        self.assertEqual(f["expected_dist"], 6.0)
        self.assertEqual(f["dist_to_max"], 6.0)
        self.assertAlmostEqual(f["dist_to_centre"], 2.0, places=5)   # Euclidean

    def test_no_forbidden_inputs(self):
        # No counter, label, outcome or true-location information among the inputs.
        forbidden = {"move", "moves", "sense", "senses", "remaining", "strategy", "lost",
                     "lostbot", "episode", "t", "progress", "action", "outcome", "label"}
        for name in FEATURE_NAMES:
            self.assertFalse(forbidden & set(name.split("_")), name)


class TestSplit(unittest.TestCase):
    def test_layouts_disjoint_and_complete(self):
        ids = np.repeat(np.arange(150), 7)
        split = layout_split(ids, seed=3)
        sets = [set(split[p].tolist()) for p in PARTS]
        self.assertEqual(set.union(*sets), set(range(150)))
        self.assertEqual(sum(len(s) for s in sets), 150)          # no overlap
        self.assertEqual([len(s) for s in sets], [105, 22, 23])
        masks = part_masks(ids, split)
        self.assertTrue((sum(m.astype(int) for m in masks.values()) == 1).all())
        # Every row of a layout is in the same part
        for p in PARTS:
            for lid in split[p][:5]:
                self.assertTrue(masks[p][ids == lid].all())

    def test_deterministic(self):
        a = layout_split(np.arange(40), seed=9)
        b = layout_split(np.arange(40), seed=9)
        for p in PARTS:
            np.testing.assert_array_equal(a[p], b[p])


class TestStandardizer(unittest.TestCase):
    def test_uses_training_statistics_only(self):
        rng = np.random.default_rng(0)
        X_train = rng.normal(5, 2, size=(1000, 3))
        X_train[:, 2] = 7.0                                  # constant column
        X_test = rng.normal(50, 9, size=(200, 3))
        s = Standardizer().fit(X_train)
        Z = s.transform(X_train)
        np.testing.assert_allclose(Z[:, :2].mean(axis=0), 0, atol=1e-6)
        np.testing.assert_allclose(Z[:, :2].std(axis=0), 1, atol=1e-5)
        self.assertEqual(s.constant.tolist(), [2])
        np.testing.assert_allclose(s.transform(X_test)[:, 0],
                                   (X_test[:, 0] - X_train[:, 0].mean()) / X_train[:, 0].std(),
                                   rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
