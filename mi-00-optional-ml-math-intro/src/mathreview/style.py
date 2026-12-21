"""One look for every chart: the same colours and fonts as the induction-heads project."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
SERIES = [BLUE, ORANGE, AQUA]  # colour-blind safe together
SEQUENTIAL = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#84b9f3", "#257de0", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("div", [BLUE, "#efefef", RED])

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "figure.dpi": 100,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titlelocation": "left", "axes.titlepad": 10,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "lines.linewidth": 2, "legend.frameon": False, "font.size": 10,
})


def canvas(width=6.4, height=3.8, cols=1, rows=1, **kwargs):
    """A figure with constrained layout. Returns (fig, axes)."""
    fig, axes = plt.subplots(rows, cols, figsize=(width, height), layout="constrained", **kwargs)
    return fig, axes


def plane(ax, limit=4.0, ticks=True):
    """Turn an axis into a square 2D plane with the origin marked, for drawing arrows."""
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect("equal")
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.axvline(0, color=MUTED, linewidth=0.8)
    if not ticks:
        ax.set_xticks([])
        ax.set_yticks([])
    return ax


def arrow(ax, vector, color=BLUE, label=None, origin=(0.0, 0.0), width=0.035, dashed=False):
    """Draw a 2D vector as an arrow, with an optional label at its tip."""
    x, y = origin
    dx, dy = float(vector[0]), float(vector[1])
    ax.annotate("", xy=(x + dx, y + dy), xytext=(x, y),
                arrowprops=dict(arrowstyle="-|>", color=color, linewidth=2.2,
                                linestyle="--" if dashed else "-", shrinkA=0, shrinkB=0))
    if label:
        norm = max(np.hypot(dx, dy), 1e-9)
        ax.text(x + dx + 0.14 * dx / norm, y + dy + 0.14 * dy / norm, label,
                color=color, ha="center", va="center", fontsize=10, fontweight="bold")
