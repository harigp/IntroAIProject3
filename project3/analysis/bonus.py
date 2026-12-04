"""Bonus: does the learned value model suggest better actions, and does that hold up?

V(s) = the Q2 MLP's prediction of ImprovedB's remaining moves from state s.

Which actions can V compare?
  V counts MOVES only. A detector reading costs no moves, so "sense" can't
  be compared fairly with "move" using V alone: under a moves-only objective,
  sensing always looks free. We therefore ask a narrower, well-defined
  question at states where ImprovedB MOVES:

      Which neighbouring cell n should the bot step into?
      Q(n) = 1 + V(belief, n)     (moving doesn't change the belief)

  The model's suggestion is argmin_n Q(n); ImprovedB's own choice is the next
  cell on its planned route.

Verification by simulation (only at states where the two disagree):
  * Hidden LostBot location: drawn from the bot's own belief P (the
    posterior), so the test only uses information the bot really has.
  * Branch "bot":   ImprovedB continues its current route unchanged.
  * Branch "model": step to the model's cell, then ImprovedB re-plans from
    there (choose_target) and carries on as usual.
  * Both branches share the same LostBot draw and random seeds (paired
    comparison). Outcome: moves until FOUND, counting the first step.
Project 2's code is imported, never modified; the strategy object is rebuilt
from the recorded belief (log P) and route, so no episode needs replaying.
"""
from __future__ import annotations

from collections import deque
from multiprocessing import get_context

import numpy as np
import torch

from .. import plots
from ..algorithms.metrics import layout_bootstrap, sign_test
from ..episodes import MOVE, SENSE
from ..features import LayoutGeometry, state_features
from ..models import MLPRegressor, predict
from .common import Data

plt = plots.plt
N_CANDIDATES = 4000        # move-states examined on test layouts
N_VERIFY = 60              # disagreement states verified by simulation
N_ROLLOUTS = 16            # paired rollouts per verified state
SEED = 2026


def load_value_model(d: Data):
    ck = torch.load(d.out / "results" / "q2_value_mlp.pt", weights_only=False)
    net = MLPRegressor(len(ck["kept"]))
    net.load_state_dict(ck["state_dict"])
    cols = [d.names.index(n) for n in ck["kept"]]

    def V(X_all):                                  # X_all: (N, 18) raw feature rows
        Z = (X_all[:, cols] - ck["mean"]) / ck["std"]
        return np.maximum(predict(net, Z.astype(np.float32)) * ck["y_scale"], 0.0)
    return V


def _next_sense_position(st, row):
    """Cell where the bot takes its next reading (end of the current route)."""
    r = row + 1
    while st["action"][r] != SENSE:
        r += 1
    return int(st["pos_index"][r])


# --------------------------------------------------------------------------- #
# Rollouts (worker processes)
# --------------------------------------------------------------------------- #
_W: dict = {}


def _init(grids, alpha, c):
    import os
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    from where_is_it.detectors import DetectorB
    _W.update(grids=grids, detector=DetectorB(alpha), c=c, ships={})


def _ship(lid):
    from where_is_it.ship import Ship
    if lid not in _W["ships"]:
        _W["ships"] = {lid: Ship(_W["grids"][lid])}
        _ = _W["ships"][lid].bfs_dist
    return _W["ships"][lid]


def _rollout(ship, P, pos, plan_or_step, lostbot, seeds, own: bool):
    from where_is_it.detectors import Outcome
    from where_is_it.pathfinding import shortest_path
    from where_is_it.strategies import ImprovedB, Move, Sense
    from where_is_it.world import World

    det_ss, strat_ss = seeds
    strat = ImprovedB(c=_W["c"])
    strat.reset(ship, _W["detector"], pos, np.random.default_rng(strat_ss))
    with np.errstate(divide="ignore"):
        strat.kb.log_p = strat.kb._normalise(np.log(P))
    world = World(ship, _W["detector"], pos, lostbot, np.random.default_rng(det_ss))
    if own:
        strat.plan = deque(plan_or_step)
    else:
        world.move(plan_or_step)
        target = strat.choose_target(plan_or_step)
        strat.plan = deque(shortest_path(ship.neighbors, strat.dist, plan_or_step, target))
    while not world.found and world.actions < 20_000:
        a = strat.next_action(world.position)
        if isinstance(a, Move):
            world.move(a.target)
        elif isinstance(a, Sense):
            strat.observe(world.position, world.sense())
        else:
            raise TypeError(a)
    assert world.found
    return world.moves


def _verify_state(task):
    from where_is_it.pathfinding import shortest_path

    ship = _ship(task["layout_id"])
    P = task["P"].astype(np.float64)
    P /= P.sum()
    pos = task["pos"]
    plan = shortest_path(ship.neighbors, ship.bfs_dist, pos, task["sense_at"])
    if plan[0] != task["bot_next"]:
        return {"index": task["index"], "skipped": "route mismatch"}
    out = {"index": task["index"], "bot": [], "model": []}
    for k in range(N_ROLLOUTS):
        ss = np.random.SeedSequence([SEED, task["index"], k])
        lb_ss, det_ss, strat_ss = ss.spawn(3)
        lostbot = int(np.random.default_rng(lb_ss).choice(ship.n, p=P))
        out["bot"].append(_rollout(ship, P, pos, plan, lostbot, (det_ss, strat_ss), own=True))
        out["model"].append(_rollout(ship, P, pos, task["model_next"], lostbot, (det_ss, strat_ss), own=False))
    return out


# --------------------------------------------------------------------------- #
def run(d: Data, processes: int = 10) -> dict:
    st = d.st
    V = load_value_model(d)
    rng = np.random.default_rng(SEED)
    cand = np.flatnonzero((st["strategy"] == 1) & (st["action"] == MOVE) & (d.part == 2))
    cand = np.sort(rng.choice(cand, size=min(N_CANDIDATES, len(cand)), replace=False))

    records = []
    for lid in np.unique(st["layout_id"][cand]):
        rows = cand[st["layout_id"][cand] == lid]
        ship = d.ds.ship(int(lid))
        geo = LayoutGeometry(ship)
        P_all = d.ds.layout_beliefs(int(lid))
        for r in rows:
            pos = int(st["pos_index"][r])
            nbrs = np.array(sorted(ship.neighbors[pos]))
            br = np.full(len(nbrs), st["belief_row"][r])
            X = state_features(geo, P_all, br, nbrs)
            q = 1.0 + V(X)
            bot_next = int(st["pos_index"][r + 1])
            j_bot = int(np.flatnonzero(nbrs == bot_next)[0])
            j_mod = int(np.argmin(q))
            # bot's step must lower the BFS distance to its next sensing cell
            records.append({"row": int(r), "layout_id": int(lid), "pos": pos, "n_nbrs": len(nbrs),
                            "bot_next": bot_next, "model_next": int(nbrs[j_mod]),
                            "q_bot": float(q[j_bot]), "q_model": float(q[j_mod]),
                            "q_spread": float(q.max() - q.min()),
                            "sense_at": _next_sense_position(st, r)})
    agree = np.array([rec["bot_next"] == rec["model_next"] for rec in records])
    gain = np.array([rec["q_bot"] - rec["q_model"] for rec in records])
    res = {"n_states": len(records), "agreement_rate": float(agree.mean()),
           "predicted_gain_when_disagree": {"mean": float(gain[~agree].mean()),
                                            "median": float(np.median(gain[~agree])),
                                            "p90": float(np.percentile(gain[~agree], 90))},
           "mean_q_spread": float(np.mean([rec["q_spread"] for rec in records])),
           "single_neighbour_states": int(sum(rec["n_nbrs"] == 1 for rec in records))}

    # ---- simulate the disagreements with the largest predicted gains ----
    dis = [rec for rec in records if rec["bot_next"] != rec["model_next"]]
    dis.sort(key=lambda rec: rec["q_bot"] - rec["q_model"], reverse=True)
    chosen = dis[:N_VERIFY]
    tasks = []
    for k, rec in enumerate(chosen):
        r = rec["row"]
        tasks.append({"index": k, "layout_id": rec["layout_id"], "pos": rec["pos"],
                      "P": d.ds.layout_beliefs(rec["layout_id"])[st["belief_row"][r]],
                      "sense_at": rec["sense_at"], "bot_next": rec["bot_next"],
                      "model_next": rec["model_next"]})
    ctx = get_context("spawn")
    with ctx.Pool(processes, initializer=_init,
                  initargs=(d.ds.grids, d.ds.config.alpha, d.ds.config.resolved().improved_c)) as pool:
        outs = []
        for i, o in enumerate(pool.imap_unordered(_verify_state, tasks)):
            outs.append(o)
            print(f"  verified {i + 1}/{len(tasks)}", flush=True)
    outs = [o for o in outs if "skipped" not in o]
    outs.sort(key=lambda o: o["index"])
    per_state = []
    for o in outs:
        rec = chosen[o["index"]]
        b, m = np.array(o["bot"], float), np.array(o["model"], float)
        per_state.append({"layout_id": rec["layout_id"], "predicted_gain": rec["q_bot"] - rec["q_model"],
                          "bot_mean": float(b.mean()), "model_mean": float(m.mean()),
                          "actual_gain": float((b - m).mean()),
                          "rollouts_model_better": int((m < b).sum()), "rollouts_bot_better": int((b < m).sum())})
    actual = np.array([p["actual_gain"] for p in per_state])
    pred = np.array([p["predicted_gain"] for p in per_state])
    lids = np.array([p["layout_id"] for p in per_state])
    est, lo, hi = layout_bootstrap(actual, lids, B=5000, seed=5)
    mb = sum(p["rollouts_model_better"] for p in per_state)
    bb = sum(p["rollouts_bot_better"] for p in per_state)
    res["verification"] = {
        "states": len(per_state), "rollouts_per_branch": N_ROLLOUTS,
        "skipped": len(tasks) - len(per_state),
        "mean_predicted_gain": float(pred.mean()), "mean_actual_gain": est, "ci_low": lo, "ci_high": hi,
        "states_model_better_on_average": int((actual > 0).sum()),
        "states_bot_better_on_average": int((actual < 0).sum()),
        "rollouts_model_better": mb, "rollouts_bot_better": bb, "sign_test_p": sign_test(mb, bb),
        "corr_predicted_actual": float(np.corrcoef(pred, actual)[0, 1]) if len(actual) > 2 else None,
        "mean_moves_bot_branch": float(np.mean([p["bot_mean"] for p in per_state])),
        "mean_moves_model_branch": float(np.mean([p["model_mean"] for p in per_state])),
        "per_state": per_state}
    d.save_json("bonus.json", res)
    _figure(d, res, gain, agree)
    return res


def _figure(d, res, gain, agree):
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.1))
    ax = axes[0]
    ax.hist(gain[~agree], bins=40, color="#257de0", alpha=0.85)
    ax.set_xlabel("predicted moves saved by the model's step")
    ax.set_ylabel("states")
    ax.set_title(f"Disagreements ({100 * (1 - res['agreement_rate']):.0f}% of {res['n_states']:,} move-states)",
                 fontsize=9)
    ax = axes[1]
    ps = res["verification"]["per_state"]
    x = [p["predicted_gain"] for p in ps]
    y = [p["actual_gain"] for p in ps]
    ax.scatter(x, y, s=14, color="#1f4e8c")
    ax.axhline(0, color="#c8372d", linewidth=1)
    ax.set_xlabel("predicted moves saved")
    ax.set_ylabel("simulated moves saved\n(mean of paired rollouts)")
    v = res["verification"]
    ax.set_title(f"Verification: mean {v['mean_actual_gain']:+.1f} moves "
                 f"[{v['ci_low']:+.1f}, {v['ci_high']:+.1f}]", fontsize=9)
    plots.save(fig, d.out / "figures" / "bonus_actions.png")
