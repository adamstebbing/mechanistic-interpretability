"""Chart helpers, so the notebooks can stay focused on ideas."""

import matplotlib.pyplot as plt
import numpy as np

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894"]

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "figure.dpi": 110,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titlelocation": "left", "axes.titlepad": 10,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "lines.linewidth": 2, "legend.frameon": False, "font.size": 10,
})


def arrows_2d(W, title, ax=None):
    """Draw each column of a 2 x n matrix as an arrow from the origin: where each feature lives."""
    W = np.asarray(W)
    if ax is None:
        _, ax = plt.subplots(figsize=(4.6, 4.6), layout="constrained")
    colours = plt.cm.viridis(np.linspace(0.05, 0.9, W.shape[1]))
    for i in range(W.shape[1]):
        ax.annotate("", xy=W[:, i], xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=colours[i], lw=2))
        ax.text(*(W[:, i] * 1.12), str(i), color=colours[i], ha="center", va="center", fontsize=10)
    ax.set(xlim=(-1.4, 1.4), ylim=(-1.4, 1.4), title=title, aspect="equal")
    ax.axhline(0, color=GRID)
    ax.axvline(0, color=GRID)
    return ax


def bars(values, title, ylabel="", labels=None, ax=None, color=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 3.2), layout="constrained")
    ax.bar(range(len(values)), values, color=color or SERIES[0])
    ax.set(title=title, ylabel=ylabel, xlabel="feature")
    if labels is not None:
        ax.set_xticks(range(len(values)), labels)
    return ax


def lines(x, series, title, xlabel, ylabel, ax=None, logx=False):
    if len(series) > len(SERIES):
        raise ValueError(f"Plot at most {len(SERIES)} lines per chart.")
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
    for (name, y), colour in zip(series.items(), SERIES):
        ax.plot(x, y, color=colour, label=name, marker="o", markersize=4)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    if logx:
        ax.set_xscale("log")
    if len(series) > 1:
        ax.legend()
    return ax


def histogram(values, title, xlabel, bins=40, ax=None, log=False):
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 3.2), layout="constrained")
    ax.hist(values, bins=bins, color=SERIES[0])
    ax.set(title=title, xlabel=xlabel, ylabel="count")
    if log:
        ax.set_yscale("log")
    return ax
