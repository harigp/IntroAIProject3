"""Shared Matplotlib style for Project 3 figures (static PNGs for the report)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# Categorical colours, fixed by entity (never by rank): baseline = slot 1, ours = slot 2.
STRATEGY_COLORS = {"baseline_b": "#257de0", "improved_b": "#f47230"}
STRATEGY_LABELS = {"baseline_b": "BaselineB (professor)", "improved_b": "ImprovedB (ours)"}
# Diverging scale for correlations: blue (-1) -> neutral gray (0) -> red (+1).
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#1f5fae", "#efefef", "#c8372d"])

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#888888", "axes.grid": True, "grid.color": "#e5e5e5",
    "grid.linewidth": 0.6, "legend.frameon": False, "lines.linewidth": 2,
})


def save(fig, path) -> None:
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
