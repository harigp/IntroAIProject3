"""Tests for Project 3 episode recording and dataset generation."""
import csv
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from project3.config import PROJECT2_RESULTS, GenerationConfig, tuned_c
from project3.episodes import (MOVE, NONE, SENSE, STATE_COLUMNS, EpisodeCheckError,
                               EpisodeDataset, RecordingStrategy, generate_dataset,
                               run_recorded_episode, verify_episode)
from where_is_it import experiments as p2
from where_is_it.detectors import DetectorB
from where_is_it.ship import generate_ship
from where_is_it.strategies import BaselineB, ImprovedB
from where_is_it.world import run_trial, sample_scenario


def rngs(seed):
    d, s = np.random.SeedSequence(seed).spawn(2)
    return np.random.default_rng(d), np.random.default_rng(s)


class SmallShipCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ship = generate_ship(11, np.random.default_rng(3))
        cls.det = DetectorB(0.3)
        cls.start, cls.lost = sample_scenario(cls.ship, np.random.default_rng(4))

    def record(self, strategy, seed=0, max_actions=20_000):
        d, s = rngs(seed)
        return run_recorded_episode(self.ship, self.det, strategy, self.start, self.lost,
                                    detector_rng=d, strategy_rng=s, max_actions=max_actions)


class TestRecording(SmallShipCase):
    def test_recording_does_not_change_behaviour(self):
        for make in (BaselineB, lambda: ImprovedB(c=10)):
            for seed in range(3):
                d, s = rngs(seed)
                plain = run_trial(self.ship, self.det, make(), self.start, self.lost,
                                  detector_rng=d, strategy_rng=s)
                recorded, _ = self.record(make(), seed)
                self.assertEqual(plain, recorded)

    def test_initial_state(self):
        _, ep = self.record(BaselineB())
        p0 = ep.belief(0)
        self.assertEqual(ep.positions[0], self.start)
        self.assertEqual((ep.moves_before[0], ep.senses_before[0]), (0, 0))
        self.assertEqual(p0[self.start], 0.0)
        others = np.delete(p0, self.start)
        np.testing.assert_allclose(others, 1.0 / (self.ship.n - 1), rtol=1e-6)
        self.assertEqual(ep.actions[0], SENSE)   # both bots sense first

    def test_alignment_and_labels(self):
        for strat in (BaselineB(), ImprovedB(c=10)):
            result, ep = self.record(strat)
            T = result.moves + result.senses
            self.assertEqual(ep.n_states, T + 1)
            self.assertEqual(ep.actions[-1], NONE)
            for t in range(T):
                if ep.actions[t] == MOVE:
                    self.assertIn(int(ep.positions[t + 1]),
                                  self.ship.neighbors[int(ep.positions[t])])
                    self.assertEqual(ep.moves_before[t + 1], ep.moves_before[t] + 1)
                    self.assertEqual(ep.belief_index[t + 1], ep.belief_index[t])
                else:
                    self.assertEqual(ep.positions[t + 1], ep.positions[t])
                    self.assertEqual(ep.belief_index[t + 1], ep.belief_index[t] + 1)
            rem = ep.remaining_moves()
            np.testing.assert_array_equal(rem, result.moves - ep.moves_before)
            self.assertEqual(rem[0], result.moves)
            self.assertEqual(rem[-1], 0)
            # Final state: on the LostBot, certain of it
            self.assertEqual(ep.positions[-1], self.lost)
            self.assertEqual(ep.belief(T)[self.lost], 1.0)

    def test_beliefs_are_distributions(self):
        _, ep = self.record(ImprovedB(c=10))
        np.testing.assert_allclose(ep.beliefs.astype(np.float64).sum(axis=1), 1.0, atol=1e-5)
        self.assertTrue((ep.beliefs >= 0).all())

    def test_snapshots_are_independent_copies(self):
        strategy = BaselineB()
        rec = RecordingStrategy(strategy)
        d, s = rngs(1)
        result = run_trial(self.ship, self.det, rec, self.start, self.lost,
                           detector_rng=d, strategy_rng=s)
        ep = rec.finish(result.found)
        before = ep.beliefs.copy()
        strategy.kb.log_p[:] = 0.0        # tamper with the live belief
        np.testing.assert_array_equal(ep.beliefs, before)
        self.assertFalse(np.shares_memory(ep.beliefs, strategy.kb.log_p))

    def test_action_cap(self):
        result, ep = self.record(BaselineB(), max_actions=5)
        self.assertFalse(result.found)
        self.assertTrue(result.hit_action_cap)
        self.assertEqual(ep.n_states, 6)
        self.assertFalse(ep.found)
        self.assertTrue(np.isnan(ep.remaining_moves()).all())

    def test_verify_catches_corruption(self):
        result, ep = self.record(BaselineB())
        bad = replace(ep, positions=ep.positions.copy())
        t = int(np.flatnonzero(ep.actions == MOVE)[0])
        bad.positions[t + 1] = bad.positions[t]   # a "move" that goes nowhere
        with self.assertRaises(EpisodeCheckError):
            verify_episode(self.ship, bad, result, self.start, self.lost)


class TestReproducesProject2(unittest.TestCase):
    """Recorded episodes must give exactly Project 2's numbers (seed 2026, alpha 0.1)."""

    def test_matches_project2_csv(self):
        with open(PROJECT2_RESULTS / "type_b.csv", newline="") as f:
            rows = {(r["strategy"], int(r["scenario_id"])): r for r in csv.DictReader(f)
                    if r["param"] == "0.1" and r["ship_id"] == "0"}
        setup = p2.Setup(seed=2026)
        ship = p2.make_ship(setup, 0)
        scenarios = p2.make_scenarios(setup, ship, 0)
        det = DetectorB(0.1)
        for j in range(3):
            start, lost = scenarios[j]
            for name, make in (("baseline_b", BaselineB),
                               ("improved_b", lambda: ImprovedB(c=tuned_c(0.1)))):
                d, s = np.random.SeedSequence([2026, 2, 0, j]).spawn(2)
                result, _ = run_recorded_episode(
                    ship, det, make(), start, lost, detector_rng=np.random.default_rng(d),
                    strategy_rng=np.random.default_rng(s), max_actions=setup.max_actions)
                row = rows[(name, j)]
                self.assertEqual((result.moves, result.senses),
                                 (int(row["moves"]), int(row["senses"])), (name, j))


class TestDataset(unittest.TestCase):
    def test_tuned_c(self):
        self.assertEqual(tuned_c(0.1), 10.0)

    def test_generate_and_load(self):
        cfg = GenerationConfig(name="t", D=11, n_layouts=3, scenarios_per_layout=2,
                               alpha=0.3, improved_c=10.0, seed=1)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            summary = generate_dataset(cfg, out, processes=1)
            ds = EpisodeDataset(out)
            self.assertEqual(len(ds.episodes), 12)
            self.assertEqual(summary["n_states"], len(ds))
            self.assertEqual(sum(int(e["n_states"]) for e in ds.episodes), len(ds))

            # Paired scenarios share layout, start and LostBot
            pairs = {}
            for e in ds.episodes:
                pairs.setdefault(e["pair_id"], []).append(e)
            for pair in pairs.values():
                self.assertEqual({e["strategy"] for e in pair}, {"baseline_b", "improved_b"})
                self.assertEqual(len({(e["layout_id"], e["start_index"], e["lostbot_index"])
                                      for e in pair}), 1)

            # The LostBot location is not stored with the states
            self.assertFalse(any("lost" in k for k in STATE_COLUMNS))

            st = ds.states
            by_id = {int(e["episode_id"]): e for e in ds.episodes}
            for i in range(0, len(ds), 7):
                e = by_id[int(st["episode_id"][i])]
                self.assertEqual(st["remaining_moves"][i],
                                 int(e["total_moves"]) - st["moves_before"][i])
                p = ds.belief(i)
                ship = ds.ship(int(st["layout_id"][i]))
                self.assertEqual(len(p), ship.n)
                self.assertAlmostEqual(float(p.sum(dtype=np.float64)), 1.0, places=4)
                self.assertEqual(tuple(ship.cells[st["pos_index"][i]]),
                                 (st["pos_r"][i], st["pos_c"][i]))

            # A stored belief equals the one from re-running that episode
            e = ds.episodes[1]
            ship = ds.ship(int(e["layout_id"]))
            d, s = np.random.SeedSequence([cfg.seed, 2, int(e["layout_id"]),
                                           int(e["scenario_id"])]).spawn(2)
            _, ep = run_recorded_episode(ship, DetectorB(cfg.alpha), ImprovedB(c=10.0),
                                         int(e["start_index"]), int(e["lostbot_index"]),
                                         detector_rng=np.random.default_rng(d),
                                         strategy_rng=np.random.default_rng(s),
                                         max_actions=cfg.max_actions)
            idx = np.flatnonzero(st["episode_id"] == int(e["episode_id"]))
            for k in (0, len(idx) // 2, len(idx) - 1):
                np.testing.assert_array_equal(ds.belief(idx[k]), ep.belief(k))

            # Resuming is a no-op; a different config is refused
            generate_dataset(cfg, out, processes=1)
            with self.assertRaises(ValueError):
                generate_dataset(replace(cfg, alpha=0.2), out, processes=1)


if __name__ == "__main__":
    unittest.main()
