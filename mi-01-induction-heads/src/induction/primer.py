"""Charts for the primer notebook: arrows, grids, bars. Small copies of the lesson 0 charts,
so this project stands on its own."""

import matplotlib.pyplot as plt
import numpy as np

from .plots import DIVERGING, GRID, INK, MUTED, SEQUENTIAL

BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
TOKENS = ["the", "cat", "sat", "mat"]


def canvas(width=6.4, height=3.8, cols=1, rows=1, **kwargs):
    return plt.subplots(rows, cols, figsize=(width, height), layout="constrained", **kwargs)


def plane(ax, limit=4.0, ticks=True):
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect("equal")
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.axvline(0, color=MUTED, linewidth=0.8)
    if not ticks:
        ax.set_xticks([])
        ax.set_yticks([])
    return ax


def arrow(ax, vector, color=BLUE, label=None, origin=(0.0, 0.0), width=None, dashed=False):
    x, y = origin
    dx, dy = float(vector[0]), float(vector[1])
    ax.annotate("", xy=(x + dx, y + dy), xytext=(x, y),
                arrowprops=dict(arrowstyle="-|>", color=color, linewidth=2.2,
                                linestyle="--" if dashed else "-", shrinkA=0, shrinkB=0))
    if label:
        norm = max(np.hypot(dx, dy), 1e-9)
        ax.text(x + dx + 0.14 * dx / norm, y + dy + 0.14 * dy / norm, label,
                color=color, ha="center", va="center", fontsize=10, fontweight="bold")


def dot_chart(angle=40.0, length_b=2.0):
    """Two arrows, the angle between them, and what the dot product says."""
    a = np.array([3.0, 0.0])
    t = np.radians(angle)
    b = length_b * np.array([np.cos(t), np.sin(t)])
    dot = a @ b
    cosine = dot / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
    fig, ax = canvas(5.4, 4.6)
    plane(ax, 4)
    arrow(ax, a, BLUE, "a")
    arrow(ax, b, ORANGE, "b")
    verdict = "pointing the same way" if dot > 0.3 else "pointing opposite ways" if dot < -0.3 else "unrelated (at right angles)"
    ax.set(title=f"angle {angle:.0f}°, dot product a·b = {dot:.2f}, cosine = {cosine:.2f}\n{verdict}")
    return fig


def projection_chart(angle=50.0):
    """The shadow of v on a direction, and what is left over once that part is removed."""
    d = np.array([1.0, 0.0])
    v = 3.0 * np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
    along = (v @ d) * d
    rest = v - along
    fig, ax = canvas(5.6, 4.4)
    plane(ax, 4)
    ax.plot([v[0], along[0]], [v[1], along[1]], color=MUTED, linestyle=":")
    arrow(ax, d * 3.6, MUTED, dashed=True)
    ax.text(3.2, -0.35, "direction", color=MUTED, fontsize=9)
    arrow(ax, v, BLUE, "v")
    arrow(ax, along, ORANGE)
    ax.text(along[0] / 2, -0.5 if abs(along[0]) > 0.5 else 0.5, "part along the direction",
            color=ORANGE, fontsize=9, ha="center", fontweight="bold")
    arrow(ax, rest, AQUA, origin=tuple(along), dashed=True)
    ax.text(along[0] + 0.1, along[1] + rest[1] / 2, " what is left", color=AQUA, fontsize=9)
    ax.set(title=f"amount of v along the direction: {v @ d:.2f}")
    return fig


def cosine_histograms(dims=(2, 10, 100, 1000), pairs=4000, seed=0):
    """How aligned are random arrows? Almost always very little, once there are many dimensions."""
    rng = np.random.default_rng(seed)
    fig, axes = canvas(3.0 * len(dims), 3.0, cols=len(dims), sharey=True)
    for ax, n in zip(axes, dims):
        a, b = rng.normal(size=(2, pairs, n))
        cos = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
        ax.hist(cos, bins=np.linspace(-1, 1, 41), color=BLUE)
        ax.set(title=f"{n} dimensions", xlabel="cosine", xlim=(-1, 1))
    axes[0].set_ylabel("random pairs")
    return fig


def _draw_grid(ax, M, limit=4.0, title=""):
    """Draw a square grid after it has been moved by M (points are rows: new = old @ M)."""
    M = np.asarray(M, dtype=float)
    ticks = np.arange(-3, 4)
    line = np.linspace(-3, 3, 30)
    for t in ticks:
        for pts in (np.stack([line, np.full_like(line, t)], 1), np.stack([np.full_like(line, t), line], 1)):
            ax.plot(*(pts @ M).T, color="#9cc6f2", linewidth=0.9)
    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]], dtype=float) @ M
    ax.fill(*square.T, color=ORANGE, alpha=0.25)
    plane(ax, limit, ticks=False)
    ax.grid(False)
    arrow(ax, M[0], BLUE, "")
    arrow(ax, M[1], ORANGE, "")
    ax.set_title(title)


def matrix_chart(a=1.0, b=0.0, c=0.0, d=1.0):
    """A 2x2 matrix [[a, b], [c, d]] as a warp of the plane. Row 1 is where the blue arrow
    (1, 0) lands, and row 2 is where the orange arrow (0, 1) lands."""
    fig, ax = canvas(5.2, 5.0)
    _draw_grid(ax, [[a, b], [c, d]], limit=4.5,
               title=f"[[{a:.1f}, {b:.1f}], [{c:.1f}, {d:.1f}]]\nblue (1,0) lands at ({a:.1f}, {b:.1f}), orange (0,1) at ({c:.1f}, {d:.1f})")
    ax.title.set_fontsize(9)
    return fig


def recipe_bars(vectors, labels, title="Each vector is a recipe"):
    """Grouped bars: one group per feature, one bar per vector. vectors: {name: values}."""
    fig, ax = canvas(6.2, 3.4)
    width = 0.8 / len(vectors)
    for i, (name, values) in enumerate(vectors.items()):
        positions = np.arange(len(labels)) + i * width
        ax.bar(positions, values, width=width * 0.92, label=name, color=[BLUE, ORANGE, AQUA][i % 3])
    ax.set_xticks(np.arange(len(labels)) + 0.4 - width / 2, labels)
    ax.set(title=title, ylabel="amount")
    ax.set_ylim(top=max(np.max(list(vectors.values())) * 1.25, 0.1))
    ax.legend(ncol=len(vectors), loc="upper center")
    return fig


def softmax(x, temperature=1.0):
    z = np.asarray(x, dtype=float) / temperature
    e = np.exp(z - z.max())
    return e / e.sum()


def softmax_chart(a=2.0, b=1.0, c=0.0, d=-1.0, temperature=1.0):
    """Four scores (logits) on the left, the probabilities softmax makes from them on the right."""
    logits = np.array([a, b, c, d])
    probs = softmax(logits, temperature)
    fig, axes = canvas(8.4, 3.4, cols=2)
    axes[0].bar(TOKENS, logits, color=[BLUE if v >= 0 else RED for v in logits])
    axes[0].set(title="Scores (logits): any size, any sign", ylim=(-6, 6))
    axes[0].axhline(0, color=MUTED, linewidth=0.8)
    axes[1].bar(TOKENS, probs, color=BLUE)
    for i, p in enumerate(probs):
        axes[1].text(i, p + 0.02, f"{p:.2f}", ha="center", fontsize=9, color=INK)
    title = "Probabilities: add up to 1" if temperature == 1.0 else f"Probabilities (temperature {temperature:.1f}): add up to 1"
    axes[1].set(title=title, ylim=(0, 1.1))
    return fig


def surprise_chart(p=0.5):
    """Loss for one prediction is -log(probability you gave to what really happened)."""
    ps = np.linspace(0.01, 1, 200)
    fig, ax = canvas(6.0, 3.6)
    ax.plot(ps, -np.log(ps), color=BLUE)
    ax.scatter([p], [max(-np.log(max(p, 1e-9)), 0.0)], color=ORANGE, s=60, zorder=3)
    ax.set(xlabel="probability given to the truth", ylabel="loss = -log(p)", ylim=(0, 5),
           title=f"p = {p:.2f} gives loss {max(-np.log(max(p, 1e-9)), 0.0):.2f}")
    return fig


def descent_1d_chart(start=-2.5, lr=0.2, steps=10):
    """Gradient descent on f(x) = (x - 1)^2. Each step moves x by -lr * slope."""
    f = lambda x: (x - 1) ** 2
    xs = [start]
    for _ in range(int(steps)):
        xs.append(xs[-1] - lr * 2 * (xs[-1] - 1))
    xs = np.array(xs)
    fig, ax = canvas(6.4, 3.8)
    grid = np.linspace(-4, 6, 200)
    ax.plot(grid, f(grid), color=BLUE)
    shown = np.clip(xs, -4, 6)
    ax.plot(shown, f(shown), color=ORANGE, marker="o", markersize=5, linewidth=1.2)
    ax.scatter([shown[0]], [f(shown[0])], color=INK, zorder=4)
    ax.set(xlim=(-4, 6), ylim=(0, 25), xlabel="x", ylabel="loss f(x)",
           title=f"learning rate {lr:.2f}: after {int(steps)} steps x = {xs[-1]:.2f}, loss = {f(xs[-1]):.2f}\n(the best possible is x = 1, loss 0)")
    ax.title.set_fontsize(9)
    return fig
