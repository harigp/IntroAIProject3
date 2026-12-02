"""Project 3 command line.

Examples:
    python -m project3.cli generate --preset debug
    python -m project3.cli generate --preset final --processes 6
    python -m project3.cli generate --preset dev --layouts 10 --out data_project3/dev10
    python -m project3.cli summary --data data_project3/debug
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path

# Parallelism comes from worker processes; one BLAS thread each.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from .config import DATA_DIR, PRESETS  # noqa: E402


def cmd_generate(args) -> None:
    from .episodes import generate_dataset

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

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
