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


def lines(x, series, title, xlabel, ylabel, reference=None, ax=None):
    """series: {name: values}, at most three. reference: (value, label) dashed line."""
    if len(series) > len(SERIES):
        raise ValueError(f"Plot at most {len(SERIES)} lines per chart.")
    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, 3.8), layout="constrained")
    for (name, y), colour in zip(series.items(), SERIES):
        ax.plot(x, y, color=colour, label=name)
    if reference:
        value, label = reference
        ax.axhline(value, color=MUTED, linestyle="--", linewidth=1.2, label=label)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    if len(series) > 1 or reference:
        ax.legend()
    return ax


def heads_grid(values, title, fmt="{:.2f}", vmax=None, ax=None):
    """One labelled square per head: rows are layers, columns are heads."""
    values = np.asarray(values)
    if ax is None:
        _, ax = plt.subplots(figsize=(4.6, 0.9 + 0.8 * len(values)), layout="constrained")
    vmax = vmax or max(values.max(), 1e-6)
    ax.imshow(values, cmap=SEQUENTIAL, vmin=0, vmax=vmax, aspect="auto")
    for (i, j), v in np.ndenumerate(values):
        ax.text(j, i, fmt.format(v), ha="center", va="center",
                color="white" if v > 0.55 * vmax else INK)
    ax.set_xticks(range(values.shape[1]), [f"head {j}" for j in range(values.shape[1])])
    ax.set_yticks(range(values.shape[0]), [f"layer {i}" for i in range(values.shape[0])])
    ax.set_title(title)
    ax.grid(False)
    ax.tick_params(length=0)
    return ax


def attention(pattern, title, period=None, ax=None):
    """Attention pattern [T,T]: each row is a position, showing where it looks."""
    pattern = np.asarray(pattern)
    if ax is None:
        _, ax = plt.subplots(figsize=(4.8, 4.4), layout="constrained")
    im = ax.imshow(pattern, cmap=SEQUENTIAL, vmin=0, vmax=1)
    if period:
        for edge in range(period, len(pattern), period):
            ax.axhline(edge - 0.5, color=MUTED, linewidth=0.7, linestyle=":")
            ax.axvline(edge - 0.5, color=MUTED, linewidth=0.7, linestyle=":")
    ax.set(title=title, xlabel="looking at position", ylabel="from position")
    ax.grid(False)
    ax.figure.colorbar(im, ax=ax, shrink=0.75, label="attention")
    return ax


def token_matrix(matrix, title, xlabel, ylabel, ax=None):
    """A [V,V] weight circuit. Red raises, blue lowers, grey does nothing."""
    matrix = np.asarray(matrix)
    if ax is None:
        _, ax = plt.subplots(figsize=(4.8, 4.4), layout="constrained")
    limit = np.abs(matrix).max()
    im = ax.imshow(matrix, cmap=DIVERGING, norm=TwoSlopeNorm(0, -limit, limit))
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.grid(False)
    ax.figure.colorbar(im, ax=ax, shrink=0.75)
    return ax


def bars(values, title, ylabel, ax=None):
    """values: {name: number}. One colour, with the value written on each bar."""
    if ax is None:
        _, ax = plt.subplots(figsize=(1.6 + 1.0 * len(values), 3.6), layout="constrained")
    drawn = ax.bar(list(values), list(values.values()), color=SERIES[0], width=0.55)
    ax.bar_label(drawn, fmt="%.2f", padding=3, color=INK)
    ax.margins(y=0.15)
    ax.grid(False, axis="x")
    ax.set(title=title, ylabel=ylabel)
    return ax


def attention_row(pattern, position, title=None):
    """One row of an attention pattern as bars: how a single position shares its attention."""
    row = np.asarray(pattern)[int(position), : int(position) + 1]
    fig, ax = plt.subplots(figsize=(7.5, 3.0), layout="constrained")
    colours = [SERIES[1] if i == row.argmax() else SERIES[0] for i in range(len(row))]
    ax.bar(range(len(row)), row, color=colours, width=0.85)
    ax.set(xlim=(-1, 64), ylim=(0, max(row.max() * 1.15, 0.2)), xlabel="position being looked at",
           ylabel="share of attention",
           title=title or f"Where position {int(position)} looks (orange = its favourite, shares add up to 1)")
    return fig


def residual_diagram():
    """A schematic of the residual stream: a whiteboard that parts read from and add to."""
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(7.6, 4.4), layout="constrained")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((2.4, 0.9), 1.2, 6.2, boxstyle="round,pad=0.05", fc="#e8f1fc", ec=SERIES[0], lw=1.5))
    ax.text(3.0, 4.0, "the residual stream\n(128 numbers,\none per position)", ha="center", va="center",
            rotation=90, color=INK, fontsize=10)
    ax.text(3.0, 0.35, "token + position\nwritten in at the start", ha="center", va="center", fontsize=9, color=MUTED)
    ax.text(3.0, 7.65, "read out at the end:\nscore for every next token", ha="center", va="center", fontsize=9, color=MUTED)
    for y, name in [(2.0, "head A"), (4.0, "head B"), (6.0, "head C")]:
        ax.add_patch(FancyBboxPatch((6.6, y - 0.55), 2.2, 1.1, boxstyle="round,pad=0.05", fc="white", ec=SERIES[2], lw=1.5))
        ax.text(7.7, y, name, ha="center", va="center", color=INK, fontsize=10)
        ax.annotate("", xy=(6.55, y + 0.2), xytext=(3.65, y + 0.2),
                    arrowprops=dict(arrowstyle="-|>", color=SERIES[0], lw=1.6))
        ax.annotate("", xy=(3.65, y - 0.2), xytext=(6.55, y - 0.2),
                    arrowprops=dict(arrowstyle="-|>", color=SERIES[1], lw=1.6))
    ax.text(5.1, 6.85, "reads", color=SERIES[0], ha="center", fontsize=9)
    ax.text(5.1, 5.1, "adds its result\n(nothing is erased)", color=SERIES[1], ha="center", fontsize=9)
    return fig
