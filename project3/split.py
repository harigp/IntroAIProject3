"""Train / validation / test split by ship layout, and standardisation.

Why split by layout instead of by state
---------------------------------------
Consecutive states of one episode are nearly identical: during a walk only
the bot's cell changes, by one step. If states were split at random, almost
every test state would have a near-copy in the training set, and the test
score would measure memorisation instead of generalisation. Splitting by
layout puts every state of a ship, from both bots and all 10 scenarios, in
one part, so the test set contains only ships the models have never seen.
Paired episodes (same scenario, both bots) share a layout, so they stay
together automatically.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

PARTS = ("train", "val", "test")


def layout_split(layout_ids, fractions=(0.70, 0.15, 0.15), seed: int = 0) -> dict:
    """Shuffle the distinct layout ids and cut them into train / val / test.
    Returns {part: sorted array of layout ids}."""
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError("fractions must sum to 1")
    ids = np.unique(np.asarray(layout_ids))
    ids = np.random.default_rng(seed).permutation(ids)
    n = len(ids)
    n_train = int(round(fractions[0] * n))
    n_val = int(round(fractions[1] * n))
    cuts = {"train": ids[:n_train], "val": ids[n_train:n_train + n_val],
            "test": ids[n_train + n_val:]}
    return {k: np.sort(v) for k, v in cuts.items()}


def part_masks(row_layout_ids, split: dict) -> dict:
    """Boolean mask per part for rows (states or episodes) with these layout ids."""
    row_layout_ids = np.asarray(row_layout_ids)
    return {p: np.isin(row_layout_ids, split[p]) for p in PARTS}


def save_split(split: dict, path: Path, seed: int) -> None:
    Path(path).write_text(json.dumps(
        {"seed": seed, **{p: split[p].tolist() for p in PARTS}}, indent=1))


def load_split(path: Path) -> dict:
    d = json.loads(Path(path).read_text())
    return {p: np.array(d[p], dtype=np.int64) for p in PARTS}


class Standardizer:
    """z = (x - mean) / std, with mean and std from the training rows only.

    A feature whose training std is 0 (a constant) is only centred, and is
    listed in ``constant`` so it can be dropped.
    """

    def fit(self, X: np.ndarray) -> "Standardizer":
        X = np.asarray(X, dtype=np.float64)
        self.mean = X.mean(axis=0)
        std = X.std(axis=0)
        self.constant = np.flatnonzero(std < 1e-12)
        std[self.constant] = 1.0
        self.std = std
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return ((np.asarray(X, dtype=np.float64) - self.mean) / self.std).astype(np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)
