"""Loading helpers shared by the analyses."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import RESULTS_DIR
from ..episodes import EpisodeDataset
from ..features import load_features
from ..split import load_split, part_masks

STAGES = ("early", "middle", "late")


@dataclass
class Data:
    ds: EpisodeDataset
    X: np.ndarray            # (N, 18) all engineered features
    names: list
    kept: list               # the 13 features kept after the redundancy check
    split: dict
    part: np.ndarray         # (N,) 0 = train, 1 = val, 2 = test
    progress: np.ndarray     # (N,) t / T: RETROSPECTIVE, for grouping results only
    stage: np.ndarray        # (N,) 0 early, 1 middle, 2 late (thirds of progress)
    out: Path

    @property
    def st(self):
        return self.ds.states

    def Xk(self, rows=None) -> np.ndarray:
        """Kept features (13 columns) for the given rows."""
        cols = [self.names.index(n) for n in self.kept]
        return self.X[:, cols] if rows is None else self.X[rows][:, cols]

    def save_json(self, name: str, obj) -> None:
        (self.out / "results").mkdir(parents=True, exist_ok=True)
        (self.out / "results" / name).write_text(json.dumps(obj, indent=2, default=float))


def load(data_dir) -> Data:
    data_dir = Path(data_dir)
    ds = EpisodeDataset(data_dir)
    X, names = load_features(data_dir)
    split = load_split(data_dir / "split.json")
    kept = json.loads((data_dir / "feature_selection.json").read_text())["kept"]
    masks = part_masks(ds.states["layout_id"], split)
    part = np.select([masks["train"], masks["val"], masks["test"]], [0, 1, 2], -1)
    st = ds.states
    # Total actions T of each state's episode (t of its terminal state).
    T = np.zeros(int(st["episode_id"].max()) + 1, dtype=np.int64)
    T[st["episode_id"][st["is_terminal"] == 1]] = st["t"][st["is_terminal"] == 1]
    progress = st["t"] / np.maximum(T[st["episode_id"]], 1)
    stage = np.minimum((progress * 3).astype(int), 2)
    out = RESULTS_DIR / ds.config.name
    return Data(ds, X, names, kept, split, part, progress, stage, out)


def per_episode_sample(d: Data, rows: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    """At most k random rows from each episode (equal weight per episode)."""
    rng = np.random.default_rng(seed)
    ep = d.st["episode_id"][rows]
    order = rng.permutation(len(rows))
    rows, ep = rows[order], ep[order]
    keep = np.zeros(len(rows), dtype=bool)
    seen: dict = {}
    for i, e in enumerate(ep):
        c = seen.get(e, 0)
        if c < k:
            keep[i] = True
            seen[e] = c + 1
    return np.sort(rows[keep])
