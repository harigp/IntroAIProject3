"""Project 3 command line.

Examples:
    python -m project3.cli generate --preset debug
    python -m project3.cli generate --preset final --processes 6
    python -m project3.cli generate --preset dev --layouts 10 --out data_project3/dev10
    python -m project3.cli summary --data data_project3/debug
    python -m project3.cli features --data data_project3/final
    python -m project3.cli split --data data_project3/final
    python -m project3.cli feature-report --data data_project3/final
    python -m project3.cli analyze q1-episodes --data data_project3/final
    python -m project3.cli analyze all --data data_project3/final
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path

from .config import DATA_DIR, PRESETS


def single_thread_workers() -> None:
    """Worker processes inherit this environment: with parallelism coming from
    the processes, each should use one BLAS thread. The main process keeps
    multithreaded BLAS for the matrix-heavy analysis commands."""
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"


def cmd_generate(args) -> None:
    from .episodes import generate_dataset

    single_thread_workers()
    cfg = PRESETS[args.preset]
    overrides = {"n_layouts": args.layouts, "scenarios_per_layout": args.scenarios,
                 "alpha": args.alpha, "D": args.D, "seed": args.seed,
                 "max_actions": args.max_actions, "improved_c": args.c}
    cfg = replace(cfg, **{k: v for k, v in overrides.items() if v is not None})
    out = Path(args.out) if args.out else DATA_DIR / cfg.name
    summary = generate_dataset(cfg, out, processes=args.processes)
    print(json.dumps(summary, indent=2))
    print(f"dataset written to {out}")


def cmd_summary(args) -> None:
    from .episodes import EpisodeDataset, summarize_episodes

    ds = EpisodeDataset(args.data)
    print(ds.config)
    print(json.dumps(summarize_episodes(ds.episodes, ds.states), indent=2))


def cmd_features(args) -> None:
    from .features import compute_dataset_features

    single_thread_workers()
    X = compute_dataset_features(args.data, processes=args.processes)
    print(f"features: {X.shape[0]:,} states x {X.shape[1]} features -> "
          f"{Path(args.data) / 'features.npz'}")


def cmd_split(args) -> None:
    import numpy as np

    from .episodes import EpisodeDataset
    from .split import PARTS, layout_split, part_masks, save_split

    ds = EpisodeDataset(args.data)
    split = layout_split(ds.states["layout_id"], seed=args.seed)
    save_split(split, Path(args.data) / "split.json", args.seed)
    masks = part_masks(ds.states["layout_id"], split)
    ep_layouts = np.array([int(e["layout_id"]) for e in ds.episodes])
    for p in PARTS:
        n_ep = int(np.isin(ep_layouts, split[p]).sum())
        print(f"{p:5s}: {len(split[p]):3d} layouts, {n_ep:5d} episodes, "
              f"{int(masks[p].sum()):9,d} states")


def cmd_feature_report(args) -> None:
    from .feature_report import run

    result = run(args.data)
    print("kept features:", ", ".join(result["kept"]))
    for d in result["dropped"]:
        print(f"dropped {d['feature']}: {d['reason']}")
    print("tables and figures in", result["out_dir"])


def cmd_report_figures(args) -> None:
    from .report_figures import run

    info = run(args.data)
    print(json.dumps(info, indent=2))


ANALYSES = ("q1-episodes", "q1-states", "q1-unsupervised", "q1-classify", "q2", "bonus")


def cmd_analyze(args) -> None:
    import importlib
    import time

    from .analysis.common import load

    d = load(args.data)
    names = ANALYSES if args.name == "all" else (args.name,)
    for name in names:
        mod = importlib.import_module(".analysis." + name.replace("-", "_").replace("q2", "q2_regression"),
                                      __package__)
        t0 = time.time()
        mod.run(d)
        print(f"{name}: done in {time.time() - t0:.0f} s -> {d.out / 'results'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Project 3: ML on LocatorBot episodes")
    sub = parser.add_subparsers(dest="command", required=True)

    g = sub.add_parser("generate", help="generate (or resume) an episode dataset")
    g.add_argument("--preset", choices=sorted(PRESETS), default="debug")
    g.add_argument("--out", default=None, help="output directory (default data_project3/<preset>)")
    g.add_argument("--layouts", type=int, default=None)
    g.add_argument("--scenarios", type=int, default=None, help="paired scenarios per layout")
    g.add_argument("--alpha", type=float, default=None)
    g.add_argument("--c", type=float, default=None, help="ImprovedB c (default: Project 2 tuned value)")
    g.add_argument("--D", type=int, default=None, help="ship is D x D")
    g.add_argument("--seed", type=int, default=None)
    g.add_argument("--max-actions", type=int, default=None)
    g.add_argument("--processes", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    g.set_defaults(func=cmd_generate)

    s = sub.add_parser("summary", help="print the sanity summary of a dataset")
    s.add_argument("--data", required=True)
    s.set_defaults(func=cmd_summary)

    f = sub.add_parser("features", help="compute engineered features for every state")
    f.add_argument("--data", required=True)
    f.add_argument("--processes", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    f.set_defaults(func=cmd_features)

    sp = sub.add_parser("split", help="split layouts 70/15/15 into train/val/test")
    sp.add_argument("--data", required=True)
    sp.add_argument("--seed", type=int, default=0)
    sp.set_defaults(func=cmd_split)

    fr = sub.add_parser("feature-report", help="feature statistics, correlations, selection")
    fr.add_argument("--data", required=True)
    fr.set_defaults(func=cmd_feature_report)

    rf = sub.add_parser("report-figures", help="descriptive figures for the report")
    rf.add_argument("--data", required=True)
    rf.set_defaults(func=cmd_report_figures)

    an = sub.add_parser("analyze", help="run a Question 1 / Question 2 / bonus analysis")
    an.add_argument("name", choices=ANALYSES + ("all",))
    an.add_argument("--data", required=True)
    an.set_defaults(func=cmd_analyze)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
