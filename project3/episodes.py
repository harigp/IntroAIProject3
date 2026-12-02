"""Recording complete LocatorBot episodes, and generating / loading datasets.

Recording without changing Project 2
------------------------------------
Project 2's ``run_trial`` returns only totals. Instead of copying the trial
loop, ``RecordingStrategy`` wraps a real strategy (BaselineB or ImprovedB) and
passes every call straight through to it, writing down the state on the way.
``run_trial`` and both bots therefore run unmodified; the wrapper consumes no
random numbers, so a recorded episode is identical to an unrecorded one with
the same seeds (this is tested).

State / action alignment
------------------------
An episode with T actions has T + 1 states s_0 .. s_T.

    s_t       = what the LocatorBot knows *before* its t-th action:
                (ship layout, belief P_t, position x_t)
    action[t] = the action taken from s_t (MOVE or SENSE); NONE for s_T
    moves_before[t], senses_before[t] = actions of each kind in 0 .. t-1

So s_0 is the initial state (uniform prior over every open cell except the
start, bot at the start, all counters 0) and s_T is the state after the last
action. For a successful episode the last action is the SENSE that returned
FOUND, and P_T puts probability 1 on the bot's own cell.

    remaining_moves[t] = total_moves - moves_before[t]

A SENSE does not change the move counter, so consecutive states can share the
same label. If an episode hits the action cap its true total is unknown, so
its labels are NaN rather than a wrong number.

Storage
-------
The belief only changes when the bot senses; a MOVE changes the position
only. Each episode therefore stores one belief snapshot per SENSE (plus the
prior), and every state points at the snapshot that was current
(``belief_index``). This is lossless and about 5x smaller than storing a
full belief for every state.
"""
from __future__ import annotations

import csv
import json
import os
import time
from dataclasses import asdict, dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from where_is_it import experiments as p2
from where_is_it.detectors import DetectorB, Outcome
from where_is_it.ship import Ship
from where_is_it.strategies import BaselineB, ImprovedB, Move, Sense, Strategy
from where_is_it.world import ORIGINAL_COST, run_trial

from .config import GenerationConfig

# Action codes (stored as int8)
MOVE, SENSE, NONE = 0, 1, -1
ACTION_NAMES = {MOVE: "MOVE", SENSE: "SENSE", NONE: "NONE"}
# Outcome codes for the most recent reading before a state
NO_OUTCOME = -1
OUTCOME_CODE = {Outcome.NO_PING: 0, Outcome.PING: 1, Outcome.FOUND: 2}
# Strategy labels used everywhere in Project 3 (0 = professor's, 1 = ours)
STRATEGY_NAMES = ("baseline_b", "improved_b")


class EpisodeCheckError(RuntimeError):
    """A recorded episode is inconsistent. This always indicates a bug."""


# --------------------------------------------------------------------------- #
# Recording
# --------------------------------------------------------------------------- #
@dataclass
class EpisodeRecord:
    positions: np.ndarray       # (T+1,) int32  open-cell index x_t
    moves_before: np.ndarray    # (T+1,) int32
    senses_before: np.ndarray   # (T+1,) int32
    actions: np.ndarray         # (T+1,) int8   action taken from s_t
    belief_index: np.ndarray    # (T+1,) int32  row of `beliefs` holding P_t
    last_outcome: np.ndarray    # (T+1,) int8   most recent reading before s_t
    beliefs: np.ndarray         # (senses+1, n) float32 snapshots
    found: bool

    @property
    def n_states(self) -> int:
        return len(self.positions)

    @property
    def total_moves(self) -> int:
        return int(self.moves_before[-1])

    @property
    def total_senses(self) -> int:
        return int(self.senses_before[-1])

    def remaining_moves(self) -> np.ndarray:
        """Target for Question 2; NaN for every state if the episode was capped."""
        if not self.found:
            return np.full(self.n_states, np.nan, dtype=np.float32)
        return (self.total_moves - self.moves_before).astype(np.float32)

    def belief(self, t: int) -> np.ndarray:
        """Belief vector over open cells in state s_t."""
        return self.beliefs[self.belief_index[t]]


class RecordingStrategy(Strategy):
    """Pass-through wrapper that records the state before every action."""

    def __init__(self, inner: Strategy):
        self.inner = inner
        self.name = inner.name

    def reset(self, ship, detector, start, rng):
        self.inner.reset(ship, detector, start, rng)
        self.position = int(start)
        self.moves = 0
        self.senses = 0
        self.last = NO_OUTCOME
        self._rows: list[tuple[int, int, int, int, int, int]] = []
        self._beliefs = [self._snapshot()]          # snapshot 0 = the prior

    def _snapshot(self) -> np.ndarray:
        # probabilities() builds a fresh array and astype() copies again, so
        # later Bayesian updates can never alter a stored snapshot.
        return self.inner.kb.probabilities().astype(np.float32, copy=True)

    def next_action(self, position: int):
        if position != self.position:
            raise EpisodeCheckError(f"world at {position}, recorder at {self.position}")
        action = self.inner.next_action(position)
        if isinstance(action, Move):
            code = MOVE
        elif isinstance(action, Sense):
            code = SENSE
        else:
            raise EpisodeCheckError(f"unknown action {action!r}")
        # The state s_t is recorded with the action chosen from it.
        self._rows.append((self.position, self.moves, self.senses, code,
                           len(self._beliefs) - 1, self.last))
        if code == MOVE:
            self.moves += 1
            self.position = int(action.target)   # World checks it is adjacent
        else:
            self.senses += 1
        return action

    def observe(self, position: int, outcome) -> None:
        self.inner.observe(position, outcome)
        self._beliefs.append(self._snapshot())
        self.last = OUTCOME_CODE[outcome]

    def finish(self, found: bool) -> EpisodeRecord:
        """Append the final state s_T and return the whole episode."""
        rows = self._rows + [(self.position, self.moves, self.senses, NONE,
                              len(self._beliefs) - 1, self.last)]
        cols = np.array(rows, dtype=np.int64).T
        return EpisodeRecord(
            positions=cols[0].astype(np.int32),
            moves_before=cols[1].astype(np.int32),
            senses_before=cols[2].astype(np.int32),
            actions=cols[3].astype(np.int8),
            belief_index=cols[4].astype(np.int32),
            last_outcome=cols[5].astype(np.int8),
            beliefs=np.stack(self._beliefs),
            found=bool(found),
        )


def run_recorded_episode(ship, detector, strategy: Strategy, start: int, lostbot: int,
                         *, detector_rng, strategy_rng, max_actions: int):
    """Run Project 2's ``run_trial`` with recording; returns (TrialResult, EpisodeRecord)."""
    recorder = RecordingStrategy(strategy)
    result = run_trial(ship, detector, recorder, start, lostbot,
                       detector_rng=detector_rng, strategy_rng=strategy_rng,
                       max_actions=max_actions)
    episode = recorder.finish(result.found)
    verify_episode(ship, episode, result, start, lostbot)
    return result, episode


def verify_episode(ship, ep: EpisodeRecord, result, start: int, lostbot: int) -> None:
    """Consistency checks run on every generated episode (cheap)."""
    def check(cond, msg):
        if not cond:
            raise EpisodeCheckError(msg)

    T = ep.n_states - 1
    check(ep.total_moves == result.moves and ep.total_senses == result.senses,
          "recorded counters differ from run_trial's result")
    check(T == result.moves + result.senses, "wrong number of states")
    check(ep.found == result.found, "found flag mismatch")
    check(ep.positions[0] == start and ep.moves_before[0] == 0
          and ep.senses_before[0] == 0 and ep.belief_index[0] == 0,
          "initial state is not the start state")
    check(len(ep.beliefs) == ep.total_senses + 1, "one snapshot per sense expected")
    check(ep.actions[-1] == NONE and (ep.actions[:-1] != NONE).all(),
          "only the final state may have action NONE")

    a = ep.actions[:-1]
    moved, sensed = a == MOVE, a == SENSE
    check((np.diff(ep.moves_before) == moved).all(), "move counter misaligned")
    check((np.diff(ep.senses_before) == sensed).all(), "sense counter misaligned")
    check((np.diff(ep.belief_index) == sensed).all(), "belief snapshots misaligned")
    same = ep.positions[1:] == ep.positions[:-1]
    check(same[sensed].all(), "position changed during a SENSE")
    for t in np.flatnonzero(moved):
        check(int(ep.positions[t + 1]) in ship.neighbors[int(ep.positions[t])],
              f"illegal move at t={t}")

    sums = ep.beliefs.astype(np.float64).sum(axis=1)
    check(np.allclose(sums, 1.0, atol=1e-4) and (ep.beliefs >= 0).all(),
          "a belief snapshot is not a probability distribution")
    check(ep.beliefs[0][start] == 0.0, "prior must exclude the start cell")
    if ep.found:
        check(ep.positions[-1] == lostbot and ep.beliefs[-1][lostbot] == 1.0,
              "a successful episode must end on the LostBot with P = 1 there")
        rem = ep.remaining_moves()
        check(rem[-1] == 0 and (np.diff(rem) <= 0).all(), "bad remaining-move labels")


# --------------------------------------------------------------------------- #
# Dataset generation
# --------------------------------------------------------------------------- #
# Per-state metadata columns (never model inputs by themselves; see Phase 3).
STATE_COLUMNS = ("episode_id", "layout_id", "strategy", "t", "pos_index", "pos_r",
                 "pos_c", "moves_before", "senses_before", "action", "last_outcome",
                 "belief_row", "is_terminal", "remaining_moves", "remaining_actions")


def p2_setup(cfg: GenerationConfig) -> p2.Setup:
    """Project 2's experiment setup, so ships, scenarios and seeds are
    generated by exactly the same code as in Project 2."""
    return p2.Setup(D=cfg.D, n_ships=cfg.n_layouts,
                    scenarios_per_ship=cfg.scenarios_per_layout,
                    seed=cfg.seed, max_actions=cfg.max_actions)


def make_strategies(cfg: GenerationConfig):
    """Fresh strategy objects, indexed by label (0 = baseline, 1 = improved)."""
    return (BaselineB(), ImprovedB(c=cfg.improved_c))


def episode_id(cfg: GenerationConfig, layout_id: int, scenario_id: int, label: int) -> int:
    return (layout_id * cfg.scenarios_per_layout + scenario_id) * 2 + label


def generate_layout(cfg: GenerationConfig, layout_id: int) -> dict:
    """Run both strategies on every scenario of one layout.

    Paired design: for scenario j both bots get the same ship, start cell,
    LostBot cell and seeds -- [seed, 2, layout, j].spawn(2) gives the detector
    stream and the strategy stream, exactly as in Project 2. Each bot gets its
    own fresh generator objects. The detector streams only stay "the same
    readings" for the first SENSE (both bots start by sensing at the start
    cell); afterwards the bots stand on different cells, so the same uniform
    random number produces different outcomes.
    """
    setup = p2_setup(cfg)
    ship = p2.make_ship(setup, layout_id)
    _ = ship.bfs_dist
    scenarios = p2.make_scenarios(setup, ship, layout_id)
    detector = DetectorB(cfg.alpha)

    cols = {k: [] for k in STATE_COLUMNS}
    beliefs, belief_episode, episodes = [], [], []
    n_rows = 0
    for j, (start, lostbot) in enumerate(scenarios):
        for label, strategy in enumerate(make_strategies(cfg)):
            det_ss, strat_ss = np.random.SeedSequence(
                [cfg.seed, 2, layout_id, j]).spawn(2)
            t0 = time.perf_counter()
            result, ep = run_recorded_episode(
                ship, detector, strategy, start, lostbot,
                detector_rng=np.random.default_rng(det_ss),
                strategy_rng=np.random.default_rng(strat_ss),
                max_actions=cfg.max_actions)
            seconds = time.perf_counter() - t0
            eid = episode_id(cfg, layout_id, j, label)
            T = ep.n_states - 1

            n = ep.n_states
            rc = ship.cells[ep.positions]
            cols["episode_id"].append(np.full(n, eid, np.int32))
            cols["layout_id"].append(np.full(n, layout_id, np.int32))
            cols["strategy"].append(np.full(n, label, np.int8))
            cols["t"].append(np.arange(n, dtype=np.int32))
            cols["pos_index"].append(ep.positions)
            cols["pos_r"].append(rc[:, 0].astype(np.int16))
            cols["pos_c"].append(rc[:, 1].astype(np.int16))
            cols["moves_before"].append(ep.moves_before)
            cols["senses_before"].append(ep.senses_before)
            cols["action"].append(ep.actions)
            cols["last_outcome"].append(ep.last_outcome)
            cols["belief_row"].append(ep.belief_index + n_rows)
            cols["is_terminal"].append((np.arange(n) == T).astype(np.int8))
            cols["remaining_moves"].append(ep.remaining_moves())
            remaining_actions = (T - np.arange(n)).astype(np.float32)
            if not ep.found:
                remaining_actions[:] = np.nan
            cols["remaining_actions"].append(remaining_actions)

            beliefs.append(ep.beliefs)
            belief_episode.append(np.full(len(ep.beliefs), eid, np.int32))
            n_rows += len(ep.beliefs)

            sr, sc = ship.cell_of(start)
            lr, lc = ship.cell_of(lostbot)
            episodes.append({
                "episode_id": eid, "pair_id": layout_id * cfg.scenarios_per_layout + j,
                "layout_id": layout_id, "scenario_id": j,
                "strategy": STRATEGY_NAMES[label], "label": label,
                "alpha": cfg.alpha, "c": cfg.improved_c if label == 1 else "",
                "D": cfg.D, "n_open": ship.n,
                "start_index": start, "start_r": sr, "start_c": sc,
                # Verification only -- never a model input.
                "lostbot_index": lostbot, "lostbot_r": lr, "lostbot_c": lc,
                "start_lost_bfs": int(ship.bfs_dist[start, lostbot]),
                "found": int(result.found), "capped": int(result.hit_action_cap),
                "total_moves": result.moves, "total_senses": result.senses,
                "total_actions": result.moves + result.senses,
                "cost_original": ORIGINAL_COST.cost(result.moves, result.senses),
                "n_states": n, "n_beliefs": len(ep.beliefs),
                "seconds": round(seconds, 4),
            })

    return {
        "layout_id": layout_id, "grid": ship.grid.copy(),
        "states": {k: np.concatenate(v) for k, v in cols.items()},
        "beliefs": np.concatenate(beliefs), "belief_episode": np.concatenate(belief_episode),
        "episodes": episodes,
    }


def shard_path(out_dir: Path, layout_id: int) -> Path:
    return out_dir / "layouts" / f"layout_{layout_id:04d}.npz"


def _save_shard(out_dir: Path, part: dict) -> None:
    path = shard_path(out_dir, part["layout_id"])
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, grid=part["grid"], beliefs=part["beliefs"],
                        belief_episode=part["belief_episode"],
                        episodes_json=np.array(json.dumps(part["episodes"])),
                        **{f"state_{k}": v for k, v in part["states"].items()})
    os.replace(tmp, path)   # a shard is either complete or absent


def _load_shard_metadata(path: Path) -> dict:
    with np.load(path) as z:
        return {"layout_id": int(path.stem.split("_")[1]), "grid": z["grid"],
                "states": {k: z[f"state_{k}"] for k in STATE_COLUMNS},
                "episodes": json.loads(str(z["episodes_json"]))}


def _worker(args):
    cfg_dict, layout_id, out_dir = args
    cfg = GenerationConfig(**cfg_dict)
    t0 = time.perf_counter()
    part = generate_layout(cfg, layout_id)
    _save_shard(Path(out_dir), part)
    return layout_id, time.perf_counter() - t0


def generate_dataset(cfg: GenerationConfig, out_dir: Path, processes: int = 1) -> dict:
    """Generate (or resume) a dataset. One compressed shard per layout holds the
    belief snapshots; at the end the metadata of all layouts is combined into
    ``episodes.csv``, ``states.npz`` and ``layouts.npz``."""
    cfg = cfg.resolved()
    out_dir = Path(out_dir)
    (out_dir / "layouts").mkdir(parents=True, exist_ok=True)
    cfg_file = out_dir / "config.json"
    if cfg_file.exists():
        old = GenerationConfig(**json.loads(cfg_file.read_text()))
        if old != cfg:
            raise ValueError(f"{out_dir} holds a dataset with a different config:\n"
                             f"{old}\nUse another --out directory.")
    cfg_file.write_text(cfg.to_json())

    todo = [i for i in range(cfg.n_layouts) if not shard_path(out_dir, i).exists()]
    print(f"[{cfg.name}] {cfg.n_layouts} layouts x {cfg.scenarios_per_layout} scenarios "
          f"x 2 strategies, alpha={cfg.alpha}, c={cfg.improved_c}, D={cfg.D}; "
          f"{cfg.n_layouts - len(todo)} cached, {len(todo)} to run "
          f"on {processes} process(es)", flush=True)

    t0 = time.perf_counter()
    jobs = [(asdict(cfg), i, str(out_dir)) for i in todo]

    def report(k, layout_id, secs):
        el = time.perf_counter() - t0
        eta = el / k * (len(todo) - k)
        print(f"  layout {layout_id:4d} done ({secs:5.1f}s)  {k}/{len(todo)}  "
              f"elapsed {el:6.0f}s  ETA {eta:6.0f}s", flush=True)

    if processes <= 1:
        for k, job in enumerate(jobs, 1):
            report(k, *_worker(job))
    elif jobs:
        with get_context("spawn").Pool(processes, initializer=_init_worker) as pool:
            for k, (lid, secs) in enumerate(pool.imap_unordered(_worker, jobs), 1):
                report(k, lid, secs)
    gen_seconds = time.perf_counter() - t0

    summary = combine_shards(cfg, out_dir)
    summary["generation_seconds_this_run"] = round(gen_seconds, 1)
    summary["processes"] = processes
    (out_dir / "generation_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def _init_worker():
    os.environ["OPENBLAS_NUM_THREADS"] = "1"


def combine_shards(cfg: GenerationConfig, out_dir: Path) -> dict:
    parts = [_load_shard_metadata(shard_path(out_dir, i)) for i in range(cfg.n_layouts)]
    episodes = [e for p in parts for e in p["episodes"]]
    with open(out_dir / "episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(episodes[0].keys()))
        w.writeheader()
        w.writerows(episodes)
    states = {k: np.concatenate([p["states"][k] for p in parts]) for k in STATE_COLUMNS}
    np.savez_compressed(out_dir / "states.npz", **states)
    np.savez_compressed(out_dir / "layouts.npz",
                        grids=np.stack([p["grid"] for p in parts]),
                        layout_ids=np.arange(cfg.n_layouts),
                        n_open=np.array([int(p["grid"].sum()) for p in parts]))
    return summarize_episodes(episodes, states)


def summarize_episodes(episodes: list[dict], states: dict) -> dict:
    """Counts used to sanity-check a dataset (not the Question 1 analysis)."""
    out = {"n_episodes": len(episodes), "n_states": int(len(states["t"])),
           "n_layouts": len({e["layout_id"] for e in episodes})}
    for label, name in enumerate(STRATEGY_NAMES):
        E = [e for e in episodes if int(e["label"]) == label]
        m = np.array([int(e["total_moves"]) for e in E])
        s = np.array([int(e["total_senses"]) for e in E])
        out[name] = {
            "episodes": len(E),
            "found": int(sum(int(e["found"]) for e in E)),
            "capped": int(sum(int(e["capped"]) for e in E)),
            "mean_moves": round(float(m.mean()), 1),
            "median_moves": float(np.median(m)),
            "max_moves": int(m.max()),
            "mean_senses": round(float(s.mean()), 1),
            "mean_actions": round(float((m + s).mean()), 1),
            "states": int((states["strategy"] == label).sum()),
            "mean_seconds_per_episode": round(float(np.mean([float(e["seconds"]) for e in E])), 3),
        }
    return out


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
class EpisodeDataset:
    """Read access to a generated dataset.

    ``states`` is a dict of equal-length arrays (one entry per state, see
    STATE_COLUMNS). Belief vectors are loaded lazily, one layout at a time.
    """

    def __init__(self, data_dir):
        self.dir = Path(data_dir)
        self.config = GenerationConfig(**json.loads((self.dir / "config.json").read_text()))
        with open(self.dir / "episodes.csv", newline="") as f:
            self.episodes = list(csv.DictReader(f))
        with np.load(self.dir / "states.npz") as z:
            self.states = {k: z[k] for k in z.files}
        with np.load(self.dir / "layouts.npz") as z:
            self.grids = z["grids"]
        self._ships: dict[int, Ship] = {}
        self._beliefs: dict[int, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.states["t"])

    def ship(self, layout_id: int) -> Ship:
        """Ship rebuilt from the stored grid; its open-cell indices are the
        same as during generation (row-major order of open cells)."""
        if layout_id not in self._ships:
            self._ships[layout_id] = Ship(self.grids[layout_id])
        return self._ships[layout_id]

    def layout_beliefs(self, layout_id: int) -> np.ndarray:
        if layout_id not in self._beliefs:
            if len(self._beliefs) >= 4:          # keep memory bounded
                self._beliefs.pop(next(iter(self._beliefs)))
            with np.load(shard_path(self.dir, layout_id)) as z:
                self._beliefs[layout_id] = z["beliefs"]
        return self._beliefs[layout_id]

    def belief(self, state: int) -> np.ndarray:
        """Belief vector (over the layout's open cells) of one state."""
        lid = int(self.states["layout_id"][state])
        return self.layout_beliefs(lid)[self.states["belief_row"][state]]
