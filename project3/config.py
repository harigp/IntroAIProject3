"""Experiment configuration for Project 3.

Every generated dataset stores its configuration as ``config.json`` next to
the data, so each result can be traced back to the exact settings that
produced it.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Read-only copies of the Project 2 results this project relies on.
PROJECT2_RESULTS = ROOT / "project2_results"
DATA_DIR = ROOT / "data_project3"
RESULTS_DIR = ROOT / "results_project3"


@dataclass(frozen=True)
class GenerationConfig:
    """Settings for one episode dataset.

    alpha = 0.1 and D = 41 are the Project 2 settings at which ImprovedB had
    its lowest cost and fewest moves (see project2_results/summary.md).
    ``improved_c`` is ImprovedB's tuned information price at that alpha; if
    left as None it is read from Project 2's tuned_params.json.
    """
    name: str = "debug"
    D: int = 41
    n_layouts: int = 8
    scenarios_per_layout: int = 3
    alpha: float = 0.1
    improved_c: float | None = None
    seed: int = 442
    max_actions: int = 20_000

    def resolved(self) -> "GenerationConfig":
        """Copy with ``improved_c`` filled in from Project 2's tuning."""
        if self.improved_c is not None:
            return self
        return replace(self, improved_c=tuned_c(self.alpha))

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True)


# Each preset has its own master seed, so the debug and development layouts
# never coincide with the final dataset's layouts.
PRESETS = {
    "debug": GenerationConfig(name="debug", n_layouts=8, scenarios_per_layout=3, seed=442),
    "dev": GenerationConfig(name="dev", n_layouts=40, scenarios_per_layout=5, seed=441),
    "final": GenerationConfig(name="final", n_layouts=150, scenarios_per_layout=10, seed=440),
}


def tuned_c(alpha: float, path: Path = PROJECT2_RESULTS / "tuned_params.json") -> float:
    """ImprovedB's tuned ``c`` for this alpha, from the Project 2 tuning run."""
    with open(path) as f:
        table = json.load(f)["B"]
    key = str(float(alpha))
    if key not in table:
        raise KeyError(f"Project 2 has no tuned c for alpha={alpha}; "
                       f"tuned values exist for {sorted(table, key=float)}")
    return float(table[key]["kwargs"]["c"])
