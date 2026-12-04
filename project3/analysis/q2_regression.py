"""Question 2: predict the remaining moves of OUR bot (ImprovedB) from a state.

Data: non-terminal ImprovedB states. Target y = remaining_moves: the moves the
bot still makes from this state until it finds the LostBot. Given only the
state, y is random (it depends on where the LostBot really is and on future
detector readings), so a model trained with squared error estimates the
AVERAGE remaining moves from that state, which is what the question asks for.

Inputs never include the LostBot location, the time step or the counters.
Split by layout; scalers are fitted on training layouts; hyper-parameters are
chosen on validation layouts; the test layouts are used once, at the end.

Models
  random guess     a value drawn at random from the training targets
  mean / median    one constant for every state (training mean / median)
  heuristic        y = a * expected_dist + b (one feature, least squares)
  linear           13 features, gradient descent with L2 (chosen on val)
  MLP              13 features -> 64-32-16 -> 1, Adam, early stopping, 3 seeds
  CNN              3 x 41 x 41 grid -> 3 conv blocks -> 1 (subsample of states)
Predictions are clamped at 0 (a negative number of moves is impossible).
"""
from __future__ import annotations

import numpy as np
import torch

from .. import plots
from ..algorithms.linreg import LinearRegression, closed_form
from ..algorithms.metrics import layout_bootstrap, regression_metrics
from ..features import state_grids
from ..models import GridCNN, MLPRegressor, predict, train_regressor
from ..split import Standardizer
from .common import STAGES, Data, per_episode_sample

plt = plots.plt
L2_GRID = (0.0, 1e-3, 1e-2, 1e-1, 1.0)
MLP_SEEDS = (0, 1, 2)
CNN_PER_EPISODE = {"train": 40, "val": 15, "test": 40}


def weighted_metrics(y, p, w) -> dict:
    """Metrics where each state has weight w (episode-weighted: w = 1 / episode length)."""
    w = w / w.sum()
    e = p - y
    mse = float((w * e ** 2).sum())
    ybar = float((w * y).sum())
    sst = float((w * (y - ybar) ** 2).sum())
    return {"MAE": float((w * np.abs(e)).sum()), "RMSE": float(np.sqrt(mse)), "MSE": mse,
            "R2": 1 - mse / sst}


def grid_tensor(d: Data, rows: np.ndarray) -> np.ndarray:
    """(N, 3, 41, 41) float16 grids. Belief channel: log(1 + n * P), so a
    uniform belief is log 2 everywhere and sharp peaks do not dominate."""
    st = d.st
    H, W = d.ds.grids.shape[1:]
    out = np.empty((len(rows), 3, H, W), dtype=np.float16)
    lids = st["layout_id"][rows]
    for lid in np.unique(lids):
        m = np.flatnonzero(lids == lid)
        r = rows[m]
        ship = d.ds.ship(int(lid))
        P = np.log1p(d.ds.layout_beliefs(int(lid))[st["belief_row"][r]] * ship.n)
        out[m] = state_grids(ship, P, st["pos_index"][r])
    return out


def run(d: Data, log=print) -> dict:
    torch.set_num_threads(max(1, torch.get_num_threads()))
    st = d.st
    ours = (st["strategy"] == 1) & (st["is_terminal"] == 0)
    rows = {p: np.flatnonzero(ours & (d.part == i)) for i, p in enumerate(("train", "val", "test"))}
    y = {p: st["remaining_moves"][r].astype(np.float64) for p, r in rows.items()}
    assert all(np.isfinite(v).all() for v in y.values()), "capped episodes present"
    scaler = Standardizer().fit(d.Xk(rows["train"]))
    Z = {p: scaler.transform(d.Xk(r)).astype(np.float32) for p, r in rows.items()}
    ed = d.names.index("expected_dist")
    clamp = lambda v: np.maximum(v, 0.0)  # noqa: E731
    preds = {p: {} for p in rows}
    res = {"n_states": {p: int(len(r)) for p, r in rows.items()},
           "n_episodes": {p: int(len(np.unique(st["episode_id"][r]))) for p, r in rows.items()},
           "target": {p: {"mean": float(v.mean()), "median": float(np.median(v)), "std": float(v.std()),
                          "max": float(v.max())} for p, v in y.items()}}

    # ---- simple reference points ----
    rng = np.random.default_rng(0)
    for p in rows:
        preds[p]["random guess"] = rng.choice(y["train"], size=len(y[p]))
        preds[p]["mean"] = np.full(len(y[p]), y["train"].mean())
        preds[p]["median"] = np.full(len(y[p]), np.median(y["train"]))
    a_b = closed_form(d.X[rows["train"], ed:ed + 1].astype(np.float64), y["train"])
    res["heuristic_fit"] = {"a": float(a_b[0][0]), "b": float(a_b[1])}
    for p, r in rows.items():
        preds[p]["heuristic (expected_dist)"] = clamp(d.X[r, ed] * a_b[0][0] + a_b[1])

    # ---- linear regression by gradient descent; L2 chosen on validation ----
    search, best = [], None
    for l2 in L2_GRID:
        m = LinearRegression(lr=0.1, epochs=1500, l2=l2).fit(Z["train"], y["train"], Z["val"], y["val"])
        mae = float(np.abs(clamp(m.predict(Z["val"])) - y["val"]).mean())
        search.append({"l2": l2, "val_MAE": mae, "val_MSE": m.history["val_mse"][-1]})
        if best is None or m.history["val_mse"][-1] < best[0]:
            best = (m.history["val_mse"][-1], l2, m)
    lin = best[2]
    w_cf, b_cf = closed_form(Z["train"].astype(np.float64), y["train"], best[1])
    res["linear"] = {"chosen_l2": best[1], "l2_search": search, "weights": dict(zip(d.kept, lin.w.tolist())),
                     "bias": lin.b, "max_abs_diff_to_closed_form": float(np.abs(lin.w - w_cf).max()),
                     "history": {k: v[::10] for k, v in lin.history.items()}}
    for p in rows:
        preds[p]["linear regression"] = clamp(lin.predict(Z[p]))

    # ---- MLP, three seeds ----
    y_scale = float(y["train"].std())
    mlp_runs, best_mlp = [], None
    for seed in MLP_SEEDS:
        log(f"MLP seed {seed}")
        net = MLPRegressor(Z["train"].shape[1])
        hist = train_regressor(net, Z["train"], y["train"], Z["val"], y["val"], y_scale=y_scale,
                               seed=seed, max_epochs=60, patience=8, log=log)
        pv = {p: clamp(predict(net, Z[p]) * y_scale) for p in rows}
        run_ = {"seed": seed, "history": hist,
                **{f"{p}_MAE": float(np.abs(pv[p] - y[p]).mean()) for p in rows},
                **{f"{p}_R2": regression_metrics(y[p], pv[p])["R2"] for p in rows}}
        mlp_runs.append(run_)
        if best_mlp is None or min(hist["val_mse"]) < best_mlp[0]:
            best_mlp = (min(hist["val_mse"]), seed, net, pv)
    for p in rows:
        preds[p]["MLP"] = best_mlp[3][p]
    res["mlp"] = {"seeds": mlp_runs, "chosen_seed": best_mlp[1],
                  "test_MAE_mean_over_seeds": float(np.mean([r["test_MAE"] for r in mlp_runs])),
                  "test_MAE_std_over_seeds": float(np.std([r["test_MAE"] for r in mlp_runs], ddof=1))}
    (d.out / "results").mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_mlp[2].state_dict(), "mean": scaler.mean, "std": scaler.std,
                "kept": d.kept, "y_scale": y_scale}, d.out / "results" / "q2_value_mlp.pt")

    # ---- metrics for every model on train / val / test ----
    eplen = np.bincount(st["episode_id"][ours])
    res["metrics"] = {}
    for name in preds["test"]:
        res["metrics"][name] = {p: regression_metrics(y[p], preds[p][name]) for p in rows}
        w = 1.0 / eplen[st["episode_id"][rows["test"]]]
        res["metrics"][name]["test_episode_weighted"] = weighted_metrics(y["test"], preds["test"][name], w)
        stg = d.stage[rows["test"]]
        res["metrics"][name]["test_by_stage"] = {
            STAGES[g]: regression_metrics(y["test"][stg == g], preds["test"][name][stg == g]) for g in range(3)}

    # ---- uncertainty: layout bootstrap of test MAE, and of the gain over the mean ----
    lid = st["layout_id"][rows["test"]]
    err = {n: np.abs(preds["test"][n] - y["test"]) for n in preds["test"]}
    res["bootstrap_test_MAE"] = {}
    for n in ("mean", "random guess", "linear regression", "MLP"):
        est, lo, hi = layout_bootstrap(err[n], lid, B=5000, seed=3)
        res["bootstrap_test_MAE"][n] = [est, lo, hi]
    for n in ("linear regression", "MLP"):
        est, lo, hi = layout_bootstrap(err["mean"] - err[n], lid, B=5000, seed=4)
        res["bootstrap_test_MAE"][f"mean minus {n}"] = [est, lo, hi]
    # per-layout test MAE
    res["per_layout_test_MAE"] = {
        int(g): {n: float(err[n][lid == g].mean()) for n in ("mean", "linear regression", "MLP")}
        for g in np.unique(lid)}
    res["layouts_where_mlp_beats_mean"] = int(sum(v["MLP"] < v["mean"] for v in res["per_layout_test_MAE"].values()))

    # ---- worst cases of the MLP ----
    e = preds["test"]["MLP"] - y["test"]
    worst = np.argsort(np.abs(e))[::-1][:max(1, len(e) // 100)]
    Xt = d.X[rows["test"]]
    feat = lambda f, idx: float(Xt[idx, d.names.index(f)].mean())  # noqa: E731
    res["worst_1pct"] = {
        "n": int(len(worst)), "mean_abs_error": float(np.abs(e[worst]).mean()),
        "share_underestimates": float((e[worst] < 0).mean()),
        "mean_true": float(y["test"][worst].mean()), "mean_pred": float(preds["test"]["MLP"][worst].mean()),
        "stage_share": [float((d.stage[rows["test"]][worst] == g).mean()) for g in range(3)],
        "features_worst_vs_all": {f: [feat(f, worst), feat(f, slice(None))]
                                  for f in ("entropy", "max_prob", "expected_dist", "dispersion", "n_open")},
        "episodes_involved": int(len(np.unique(st["episode_id"][rows["test"]][worst]))),
    }

    # ---- CNN on the raw grids (subsample of states) ----
    sub = {p: per_episode_sample(d, rows[p], k, seed=30 + i)
           for i, (p, k) in enumerate(CNN_PER_EPISODE.items())}
    log("building CNN inputs: " + ", ".join(f"{p} {len(r):,}" for p, r in sub.items()))
    G = {p: grid_tensor(d, r) for p, r in sub.items()}
    ys = {p: st["remaining_moves"][r].astype(np.float64) for p, r in sub.items()}
    torch.manual_seed(0)
    cnn = GridCNN()
    hist_cnn = train_regressor(cnn, G["train"], ys["train"], G["val"], ys["val"], y_scale=y_scale,
                               seed=0, max_epochs=25, patience=5, batch=256, log=log)
    pc = clamp(predict(cnn, G["test"], batch=1024) * y_scale)
    # every model on the same subsample of test states, so the comparison is fair
    pos = np.searchsorted(rows["test"], sub["test"])
    res["cnn"] = {"n": {p: int(len(r)) for p, r in sub.items()}, "history": hist_cnn,
                  "test_subsample": {"CNN": regression_metrics(ys["test"], pc),
                                     **{n: regression_metrics(ys["test"], preds["test"][n][pos])
                                        for n in ("mean", "linear regression", "MLP")}},
                  "train_subsample_MAE": float(np.abs(clamp(predict(cnn, G["train"], 1024) * y_scale)
                                                      - ys["train"]).mean())}
    del G
    d.save_json("q2_regression.json", res)
    _figures(d, res, preds, y, rows, lin, mlp_runs, hist_cnn)
    return res


def _figures(d, res, preds, y, rows, lin, mlp_runs, hist_cnn):
    fig_dir = d.out / "figures"
    names = ["random guess", "median", "mean", "heuristic (expected_dist)", "linear regression", "MLP"]
    M = res["metrics"]

    # Model comparison: test MAE and R^2
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.0))
    cols = ["#bbbbbb"] * 4 + ["#257de0", "#1f4e8c"]
    for ax, key in zip(axes, ("MAE", "R2")):
        v = [M[n]["test"][key] for n in names]
        ax.barh(range(len(v)), v, color=cols)
        for k, x in enumerate(v):
            ax.text(max(x, 0) + (0.01 if key == "R2" else 1), k, f"{x:.2f}" if key == "R2" else f"{x:.1f}",
                    va="center", fontsize=7.5)
        ax.set_yticks(range(len(v)), names if key == "MAE" else [], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("test MAE (moves, lower is better)" if key == "MAE" else "test R² (higher is better)")
    axes[1].axvline(0, color="#888888", linewidth=0.8)
    axes[1].set_xlim(min(-0.1, min(M[n]["test"]["R2"] for n in names) - 0.05), 1)
    plots.save(fig, fig_dir / "q2_model_comparison.png")

    # Loss curves
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 2.8))
    h = lin.history
    axes[0].plot(h["train_mse"], color="#257de0", label="train")
    axes[0].plot(h["val_mse"], color="#f47230", label="validation")
    axes[0].set_title("Linear regression (GD)", fontsize=9)
    axes[0].set_xlabel("iteration")
    for r, ls in zip(mlp_runs, ("-", "--", ":")):
        axes[1].plot(np.arange(1, len(r["history"]["train_mse"]) + 1), r["history"]["train_mse"],
                     color="#257de0", linestyle=ls)
        axes[1].plot(np.arange(1, len(r["history"]["val_mse"]) + 1), r["history"]["val_mse"],
                     color="#f47230", linestyle=ls)
    axes[1].set_title("MLP (3 seeds)", fontsize=9)
    axes[1].set_xlabel("epoch")
    x = np.arange(1, len(hist_cnn["train_mse"]) + 1)
    axes[2].plot(x, hist_cnn["train_mse"], color="#257de0", label="train")
    axes[2].plot(x, hist_cnn["val_mse"], color="#f47230", label="validation")
    axes[2].set_title("CNN on raw grids", fontsize=9)
    axes[2].set_xlabel("epoch")
    axes[0].set_ylabel("MSE (moves²)")
    axes[0].legend(fontsize=7.5)
    lo = min(min(h["val_mse"]), min(min(r["history"]["train_mse"]) for r in mlp_runs), min(hist_cnn["train_mse"]))
    for ax in axes:
        ax.set_ylim(lo * 0.9, M["mean"]["train"]["MSE"] * 1.15)
    plots.save(fig, fig_dir / "q2_loss_curves.png")

    # Predicted vs actual, residuals (test)
    yt = y["test"]
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.9))
    lim = np.percentile(yt, 99.5)
    for ax, n in zip(axes[:2], ("linear regression", "MLP")):
        ax.hexbin(np.minimum(yt, lim), np.minimum(preds["test"][n], lim), gridsize=45, cmap="Blues",
                  bins="log", mincnt=1, linewidths=0)
        ax.plot([0, lim], [0, lim], color="#c8372d", linewidth=1)
        ax.set_xlabel("actual remaining moves")
        ax.set_ylabel("predicted")
        ax.set_title(f"{n} (test)", fontsize=9)
    ax = axes[2]
    p = preds["test"]["MLP"]
    bins = np.linspace(0, np.percentile(p, 99.5), 25)
    idx = np.digitize(p, bins)
    centers, med, q1, q3 = [], [], [], []
    for b in range(1, len(bins)):
        m = idx == b
        if m.sum() > 50:
            r = yt[m] - p[m]
            centers.append((bins[b - 1] + bins[b]) / 2)
            med.append(np.median(r))
            q1.append(np.percentile(r, 25))
            q3.append(np.percentile(r, 75))
    ax.fill_between(centers, q1, q3, color="#257de0", alpha=0.3, label="middle 50 %")
    ax.plot(centers, med, color="#1f4e8c", label="median")
    ax.axhline(0, color="#c8372d", linewidth=1)
    ax.set_xlabel("MLP prediction")
    ax.set_ylabel("actual − predicted")
    ax.set_title("MLP residuals (test)", fontsize=9)
    ax.legend(fontsize=7)
    plots.save(fig, fig_dir / "q2_pred_vs_actual.png")

    # MAE by stage and per test layout
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.0), gridspec_kw={"width_ratios": [1, 1.3]})
    ax = axes[0]
    x = np.arange(3)
    for k, (n, c) in enumerate((("mean", "#bbbbbb"), ("linear regression", "#257de0"), ("MLP", "#1f4e8c"))):
        ax.bar(x + (k - 1) * 0.27, [M[n]["test_by_stage"][s]["MAE"] for s in STAGES], width=0.27,
               color=c, label=n)
    ax.set_xticks(x, STAGES)
    ax.set_ylabel("test MAE (moves)")
    ax.set_title("By stage of the episode", fontsize=9)
    ax.legend(fontsize=7)
    ax = axes[1]
    per = res["per_layout_test_MAE"]
    order = sorted(per, key=lambda g: per[g]["mean"])
    xs = np.arange(len(order))
    ax.scatter(xs, [per[g]["mean"] for g in order], color="#999999", s=14, label="mean")
    ax.scatter(xs, [per[g]["MLP"] for g in order], color="#1f4e8c", s=14, label="MLP")
    for i, g in enumerate(order):
        ax.plot([i, i], [per[g]["mean"], per[g]["MLP"]], color="#cccccc", linewidth=0.8, zorder=0)
    ax.set_xticks([])
    ax.set_xlabel("test layout (sorted by the mean-predictor's error)")
    ax.set_ylabel("MAE (moves)")
    ax.set_title(f"Every test layout ({res['layouts_where_mlp_beats_mean']} of {len(per)} improved)", fontsize=9)
    ax.legend(fontsize=7)
    plots.save(fig, fig_dir / "q2_by_stage_layout.png")
