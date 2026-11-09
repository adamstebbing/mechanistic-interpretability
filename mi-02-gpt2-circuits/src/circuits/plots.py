"""Chart helpers, so the notebooks can stay focused on ideas."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894"]  # blue, orange, aqua: colour-blind safe together
SEQUENTIAL = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#84b9f3", "#257de0", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("div", ["#257de0", "#efefef", "#ec4647"])

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "figure.dpi": 110,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titlelocation": "left", "axes.titlepad": 10,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "lines.linewidth": 2, "legend.frameon": False, "font.size": 10,
})


def heads_heatmap(values, title, limit=None, ax=None, label_top=0):
    """12x12 grid of heads, rows are layers. Red is positive, blue is negative, centred on zero.

    label_top: write the value in the `label_top` squares with the largest magnitude.
    """
    values = np.asarray(values, dtype=float)
    if ax is None:
        _, ax = plt.subplots(figsize=(6.2, 5), layout="constrained")
    limit = limit or max(np.abs(values).max(), 1e-6)
    image = ax.imshow(values, cmap=DIVERGING, norm=TwoSlopeNorm(0, -limit, limit), aspect="equal")
    ax.set_xticks(range(values.shape[1]))
    ax.set_yticks(range(values.shape[0]))
    ax.set(title=title, xlabel="head", ylabel="layer")
    ax.grid(False)
    ax.tick_params(length=0)
    if label_top:
        for idx in np.argsort(-np.abs(values).ravel())[:label_top]:
            i, j = divmod(idx, values.shape[1])
            ax.text(j, i, f"{values[i, j]:.1f}" if limit > 1 else f"{values[i, j]:.2f}",
                    ha="center", va="center", fontsize=7, color=INK)
    ax.figure.colorbar(image, ax=ax, shrink=0.7)
    return ax


def top_bars(values, labels, title, n=10, ax=None, xlabel=""):
    """Horizontal bars for the `n` entries with the largest magnitude."""
    values = np.asarray(values, dtype=float).ravel()
    order = np.argsort(-np.abs(values))[:n][::-1]
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 0.35 * n + 1.2), layout="constrained")
    ax.barh([labels[i] for i in order], values[order],
            color=[DIVERGING(0.95) if values[i] > 0 else DIVERGING(0.05) for i in order])
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set(title=title, xlabel=xlabel)
    ax.grid(axis="y", visible=False)
    return ax


def head_labels():
    return [f"{l}.{h}" for l in range(12) for h in range(12)]


def layer_position_grid(values, token_labels, title, limit=1.0, ax=None, cbar_label="share of the answer recovered"):
    """Layers (rows) by token positions (columns)."""
    values = np.asarray(values, dtype=float)
    if ax is None:
        _, ax = plt.subplots(figsize=(8.5, 4.6), layout="constrained")
    image = ax.imshow(values, cmap=DIVERGING, norm=TwoSlopeNorm(0, -limit, limit), aspect="auto")
    ax.set_xticks(range(len(token_labels)), token_labels, rotation=60, ha="right")
    ax.set_yticks(range(values.shape[0]))
    ax.set(title=title, ylabel="layer")
    ax.grid(False)
    ax.tick_params(length=0)
    ax.figure.colorbar(image, ax=ax, shrink=0.8, label=cbar_label)
    return ax


def compare(x, y, labels, title, xlabel, ylabel, annotate=6, ax=None):
    """Scatter of two estimates of the same thing, with the largest points named."""
    x, y = np.asarray(x).ravel(), np.asarray(y).ravel()
    if ax is None:
        _, ax = plt.subplots(figsize=(5.4, 5.2), layout="constrained")
    ax.scatter(x, y, s=14, color=SERIES[0], alpha=0.7)
    lim = max(np.abs(x).max(), np.abs(y).max()) * 1.1
    ax.plot([-lim, lim], [-lim, lim], color=MUTED, linestyle="--", linewidth=1)
    for i in np.argsort(-np.maximum(np.abs(x), np.abs(y)))[:annotate]:
        ax.annotate(labels[i], (x[i], y[i]), fontsize=8, color=INK, xytext=(4, 3), textcoords="offset points")
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    return ax


def bars_compare(names, series, title, ylabel, ax=None):
    """Grouped bars: series is {name: values}, at most three."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, 3.8), layout="constrained")
    width = 0.8 / len(series)
    for k, ((name, vals), colour) in enumerate(zip(series.items(), SERIES)):
        ax.bar(np.arange(len(names)) + k * width, vals, width, color=colour, label=name)
    ax.set_xticks(np.arange(len(names)) + width * (len(series) - 1) / 2, names, rotation=20, ha="right")
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.set(title=title, ylabel=ylabel)
    ax.grid(axis="x", visible=False)
    if len(series) > 1:
        ax.legend()
    return ax
