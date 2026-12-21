"""Charts for the maths review. Every function returns a Figure, so `explore` can redraw it."""

import numpy as np

from .style import (AQUA, BLUE, DIVERGING, INK, MUTED, ORANGE, RED, SEQUENTIAL, arrow, canvas,
                    plane)


# --- 1. Functions and fitting ---------------------------------------------------------------

def line_chart(a=1.0, b=0.0):
    """y = a x + b, with one worked point so you can read the numbers off."""
    fig, ax = canvas(6.4, 3.6)
    x = np.linspace(-4, 4, 100)
    ax.plot(x, a * x + b, color=BLUE)
    ax.scatter([1], [a + b], color=ORANGE, zorder=3)
    ax.annotate(f"input 1 gives output {a + b:.1f}", (1, a + b), xytext=(10, -18),
                textcoords="offset points", color=ORANGE)
    ax.set(xlim=(-4, 4), ylim=(-10, 10), xlabel="x (the input)", ylabel="y (the output)",
           title=f"y = {a:.1f} x + {b:.1f}")
    return fig


def fit_data():
    """Twelve noisy points that roughly follow a line. Fixed, so everyone sees the same ones."""
    rng = np.random.default_rng(4)
    x = np.linspace(-3, 3, 12)
    return x, 1.5 * x + 1.0 + rng.normal(0, 1.0, size=x.shape)


def fit_chart(a=0.0, b=0.0):
    """The data, a candidate line, and the gaps between them. Smaller gaps mean a better line."""
    x, y = fit_data()
    guess = a * x + b
    error = np.mean((y - guess) ** 2)
    fig, ax = canvas(6.4, 3.8)
    grid = np.linspace(-3.5, 3.5, 50)
    ax.plot(grid, a * grid + b, color=BLUE, label=f"your line: y = {a:.1f} x + {b:.1f}")
    ax.vlines(x, y, guess, color=RED, linewidth=1.4, alpha=0.8, label="gaps (errors)")
    ax.scatter(x, y, color=INK, zorder=3, s=22, label="data")
    ax.set(xlim=(-3.5, 3.5), ylim=(-8, 8), xlabel="x", ylabel="y",
           title=f"Average squared gap = {error:.2f}")
    ax.legend(loc="upper left")
    return fig


def best_line():
    x, y = fit_data()
    a, b = np.polyfit(x, y, 1)
    return a, b, np.mean((y - (a * x + b)) ** 2)


def function_panels(functions, low=-3.0, high=3.0, ylim=None):
    """Side-by-side graphs of several functions. functions: {title: callable}."""
    fig, axes = canvas(3.4 * len(functions), 3.2, cols=len(functions), sharey=True)
    axes = np.atleast_1d(axes)
    x = np.linspace(low, high, 200)
    for ax, (title, f) in zip(axes, functions.items()):
        ax.plot(x, f(x), color=BLUE)
        ax.set(title=title, xlabel="input")
        if ylim:
            ax.set_ylim(*ylim)
    axes[0].set_ylabel("output")
    return fig


def surface_chart(f, title, low=-3.0, high=3.0, xlabel="input 1", ylabel="input 2"):
    """A function of two numbers, drawn as a colour map. Red is high, blue is low."""
    fig, ax = canvas(5.2, 4.4)
    xs = np.linspace(low, high, 120)
    X, Y = np.meshgrid(xs, xs)
    Z = f(X, Y)
    limit = np.abs(Z).max()
    im = ax.imshow(Z, extent=(low, high, low, high), origin="lower", cmap=DIVERGING,
                   vmin=-limit, vmax=limit)
    ax.grid(False)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    fig.colorbar(im, ax=ax, shrink=0.8, label="output")
    return fig


# --- 2. Vectors -----------------------------------------------------------------------------

def vector_chart(x=2.0, y=1.0):
    """One vector as an arrow, with its two numbers shown as a walk: right, then up."""
    fig, ax = canvas(5.0, 4.6)
    plane(ax, 4)
    ax.plot([0, x], [0, 0], color=MUTED, linestyle=":", linewidth=1.4)
    ax.plot([x, x], [0, y], color=MUTED, linestyle=":", linewidth=1.4)
    arrow(ax, (x, y), BLUE, f"({x:.1f}, {y:.1f})")
    ax.set(title=f"The vector [{x:.1f}, {y:.1f}] is: go {x:.1f} across, {y:.1f} up")
    return fig


U, V = np.array([2.0, 1.0]), np.array([-1.0, 2.0])


def combine_chart(a=1.0, b=1.0):
    """The recipe a*u + b*v: scale each arrow, then lay them tip to tail."""
    fig, ax = canvas(5.2, 4.8)
    plane(ax, 5)
    au, bv = a * U, b * V
    arrow(ax, U, BLUE, "u", width=0.02)
    arrow(ax, V, ORANGE, "v", width=0.02)
    arrow(ax, au, BLUE, dashed=True)
    arrow(ax, bv, ORANGE, origin=tuple(au), dashed=True)
    arrow(ax, au + bv, AQUA, "result")
    ax.set(title=f"{a:.1f} u + {b:.1f} v = [{(au + bv)[0]:.1f}, {(au + bv)[1]:.1f}]")
    return fig


def norm_chart(x=3.0, y=4.0):
    """Length of a vector from the Pythagoras triangle, and the same direction at length 1."""
    length = np.hypot(x, y)
    fig, ax = canvas(5.2, 4.8)
    plane(ax, 5)
    ax.plot([0, x], [0, 0], color=MUTED, linestyle=":")
    ax.plot([x, x], [0, y], color=MUTED, linestyle=":")
    arrow(ax, (x, y), BLUE, f"length {length:.2f}")
    if length > 1e-6:
        arrow(ax, (x / length, y / length), ORANGE)
        ax.annotate("same direction,\nlength 1", (x / length, y / length), xytext=(14, -22),
                    textcoords="offset points", color=ORANGE, fontsize=9)
    ax.set(title=f"length = sqrt({x:.1f}² + {y:.1f}²) = {length:.2f}")
    return fig


WORDS = {  # invented coordinates, only to illustrate "similar things sit close together"
    "cat": (2.6, 2.4), "dog": (3.0, 2.0), "kitten": (2.2, 2.9), "lion": (3.3, 3.0),
    "car": (-2.6, -2.2), "truck": (-3.0, -1.6), "bus": (-2.2, -1.5), "bike": (-1.4, -2.7),
    "apple": (-1.8, 2.6), "pear": (-2.4, 2.0), "banana": (-1.2, 3.0),
}


def word_map():
    """A made-up 2D 'meaning map'. Real models use hundreds of dimensions."""
    fig, ax = canvas(6.0, 4.6)
    colours = {"animals": BLUE, "vehicles": ORANGE, "fruit": AQUA}
    groups = {"animals": ["cat", "dog", "kitten", "lion"], "vehicles": ["car", "truck", "bus", "bike"],
              "fruit": ["apple", "pear", "banana"]}
    for name, words in groups.items():
        pts = np.array([WORDS[w] for w in words])
        ax.scatter(*pts.T, color=colours[name], s=40, label=name, zorder=3)
        for w, (px, py) in zip(words, pts):
            ax.annotate(w, (px, py), xytext=(5, 5), textcoords="offset points", fontsize=9, color=INK)
    plane(ax, 4)
    ax.legend(loc="lower right")
    ax.set(title="An invented 'meaning map': similar words end up close together")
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


# --- 3. Dot products ------------------------------------------------------------------------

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
    ax.text(along[0] / 2, -0.5 if abs(along[0]) > 0.5 else 0.5, "the part along it",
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


# --- 4. Matrices ----------------------------------------------------------------------------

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


def grid_panels(matrices):
    """Several warps side by side. matrices: {title: 2x2 matrix}."""
    fig, axes = canvas(3.6 * len(matrices), 3.7, cols=len(matrices))
    for ax, (title, M) in zip(np.atleast_1d(axes), matrices.items()):
        _draw_grid(ax, M, limit=4.5, title=title)
    return fig


def matrix_heat(M, title="", xlabel="", ylabel="", ax=None, fmt="{:.1f}"):
    """A matrix as a coloured table with the numbers printed in. Red is positive, blue negative."""
    M = np.asarray(M, dtype=float)
    own = ax is None
    if own:
        fig, ax = canvas(0.7 * M.shape[1] + 1.5, 0.6 * M.shape[0] + 1.3)
    limit = max(np.abs(M).max(), 1e-9)
    ax.imshow(M, cmap=DIVERGING, vmin=-limit, vmax=limit, aspect="equal")
    for (i, j), value in np.ndenumerate(M):
        ax.text(j, i, fmt.format(value), ha="center", va="center", fontsize=9,
                color="white" if abs(value) > 0.6 * limit else INK)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.set_xticks(range(M.shape[1]))
    ax.set_yticks(range(M.shape[0]))
    ax.grid(False)
    ax.tick_params(length=0)
    return ax.figure


# --- 5. Probability and softmax -------------------------------------------------------------

def softmax(x, temperature=1.0):
    z = np.asarray(x, dtype=float) / temperature
    e = np.exp(z - z.max())
    return e / e.sum()


TOKENS = ["the", "cat", "sat", "mat"]
TRUE_P = np.array([0.5, 0.25, 0.15, 0.10])


def sampling_chart(n=20):
    """Draw n samples from a known distribution. Few samples look noisy, many match the truth."""
    stream = np.random.default_rng(7).choice(4, size=5000, p=TRUE_P)
    freq = np.bincount(stream[: int(n)], minlength=4) / max(int(n), 1)
    fig, ax = canvas(6.0, 3.4)
    pos = np.arange(4)
    ax.bar(pos - 0.2, TRUE_P, 0.38, color=BLUE, label="true probabilities")
    ax.bar(pos + 0.2, freq, 0.38, color=ORANGE, label=f"share of {int(n)} samples")
    ax.set_xticks(pos, TOKENS)
    ax.set(ylim=(0, 0.8), ylabel="probability", title="What you draw gets closer to the truth as you draw more")
    ax.legend()
    return fig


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
    axes[1].set(title=f"Probabilities (temperature {temperature:.1f}): add up to 1", ylim=(0, 1.1))
    return fig


def weights_chart(s1=0.0, s2=0.0, s3=2.0, s4=0.0):
    """Attention in miniature: scores become weights, weights average the values."""
    scores = np.array([s1, s2, s3, s4])
    values = np.array([10.0, 20.0, 30.0, 40.0])
    w = softmax(scores)
    fig, axes = canvas(8.4, 3.4, cols=2)
    axes[0].bar(["pos 1", "pos 2", "pos 3", "pos 4"], w, color=AQUA)
    for i, p in enumerate(w):
        axes[0].text(i, p + 0.02, f"{p:.2f}", ha="center", fontsize=9)
    axes[0].set(title="Attention weights (softmax of the scores)", ylim=(0, 1.1))
    axes[1].bar(["pos 1", "pos 2", "pos 3", "pos 4"], values, color=MUTED, alpha=0.5)
    axes[1].axhline(w @ values, color=ORANGE)
    axes[1].text(-0.4, w @ values + 1.5, f"output {w @ values:.1f}", color=ORANGE, ha="left", fontweight="bold")
    axes[1].set(title="Values at each position, and the weighted average", ylim=(0, 48))
    return fig


# --- 6. Logs and cross-entropy --------------------------------------------------------------

def log_chart():
    """exp and log are mirror images across the diagonal."""
    fig, axes = canvas(8.0, 3.5, cols=2)
    x = np.linspace(-3, 3, 200)
    axes[0].plot(x, np.exp(x), color=BLUE)
    axes[0].set(title="exp(x): explodes as x grows", xlabel="x", ylabel="exp(x)", ylim=(0, 21))
    p = np.linspace(0.01, 20, 400)
    axes[1].plot(p, np.log(p), color=ORANGE)
    axes[1].axhline(0, color=MUTED, linewidth=0.8)
    axes[1].set(title="log(x): grows slowly, and dives below 0 when x < 1", xlabel="x", ylabel="log(x)")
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


def ce_chart(logit_true=2.0):
    """Four options, the first is the right answer. How much does the model's confidence cost it?"""
    logits = np.array([logit_true, 1.0, 0.0, -1.0])
    probs = softmax(logits)
    fig, ax = canvas(6.0, 3.5)
    ax.bar(TOKENS, probs, color=[AQUA, BLUE, BLUE, BLUE])
    for i, q in enumerate(probs):
        ax.text(i, q + 0.02, f"{q:.2f}", ha="center", fontsize=9)
    ax.set(ylim=(0, 1.1), ylabel="probability",
           title=f"True answer is 'the' (green).  Loss = -log({probs[0]:.2f}) = {-np.log(probs[0]):.2f}")
    return fig


def entropy_chart(p=0.5):
    """Uncertainty of a coin that lands heads with probability p."""
    ps = np.linspace(0.001, 0.999, 300)
    H = lambda q: -(q * np.log(q) + (1 - q) * np.log(1 - q))
    fig, ax = canvas(6.0, 3.5)
    ax.plot(ps, H(ps), color=BLUE)
    q = min(max(p, 0.001), 0.999)
    ax.scatter([q], [H(q)], color=ORANGE, s=60, zorder=3)
    ax.set(xlabel="probability of heads", ylabel="entropy (nats)", ylim=(0, 0.8),
           title=f"A coin with p = {p:.2f} has entropy {H(q):.2f}\n(the lowest average loss any guesser can reach)")
    return fig


# --- 7. Derivatives and gradient descent ------------------------------------------------------

def wiggly(x):
    return 0.2 * x ** 3 - x


def wiggly_slope(x):
    return 0.6 * x ** 2 - 1


def slope_chart(x0=1.0, h=1.5):
    """A secant line between two nearby points. As h shrinks it becomes the tangent."""
    x = np.linspace(-3, 3, 200)
    x1 = x0 + h
    secant = (wiggly(x1) - wiggly(x0)) / h if abs(h) > 1e-9 else wiggly_slope(x0)
    fig, ax = canvas(6.4, 4.0)
    ax.plot(x, wiggly(x), color=BLUE)
    line_x = np.linspace(x0 - 2, x0 + 2, 10)
    ax.plot(line_x, wiggly(x0) + secant * (line_x - x0), color=ORANGE)
    ax.scatter([x0, x1], [wiggly(x0), wiggly(x1)], color=[INK, ORANGE], zorder=3)
    ax.set(xlim=(-3, 3), ylim=(-3.5, 3.5), xlabel="x", ylabel="f(x)",
           title=f"gap h = {h:.2f}: slope between the two dots = {secant:.2f}\ntrue slope at the black dot: {wiggly_slope(x0):.2f}")
    ax.title.set_fontsize(9)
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


def bowl_chart():
    """A loss that depends on two knobs. Arrows show the downhill direction at each point."""
    xs = np.linspace(-3, 3, 200)
    X, Y = np.meshgrid(xs, xs)
    Z = 0.5 * X ** 2 + 1.5 * Y ** 2
    fig, ax = canvas(5.6, 4.8)
    cs = ax.contourf(X, Y, Z, levels=12, cmap=SEQUENTIAL)
    gx, gy = np.meshgrid(np.linspace(-2.5, 2.5, 7), np.linspace(-2.5, 2.5, 7))
    ax.quiver(gx, gy, -gx, -3 * gy, color=ORANGE, angles="xy", scale=45, width=0.004)
    ax.grid(False)
    ax.set_aspect("equal")
    ax.set(title="Loss over two knobs (darker = higher)\nOrange arrows point downhill",
           xlabel="knob 1", ylabel="knob 2")
    ax.title.set_fontsize(9)
    fig.colorbar(cs, ax=ax, shrink=0.8, label="loss")
    return fig


def fit_gradient(a, b):
    """Exact slopes of the average squared gap with respect to the two knobs of a line."""
    x, y = fit_data()
    err = (a * x + b) - y
    return np.mean(2 * err * x), np.mean(2 * err)


def descend_fit(lr=0.05, steps=30, start=(-2.0, -3.0)):
    """Gradient descent on the line-fitting loss. Returns the path of (a, b) and the losses."""
    x, y = fit_data()
    a, b = start
    path, losses = [(a, b)], [np.mean((y - (a * x + b)) ** 2)]
    for _ in range(int(steps)):
        ga, gb = fit_gradient(a, b)
        a, b = a - lr * ga, b - lr * gb
        path.append((a, b))
        losses.append(np.mean((y - (a * x + b)) ** 2))
    return np.array(path), np.array(losses)


def fit_descent_chart(lr=0.05, steps=30):
    """Left: the path of the two knobs across the loss landscape. Right: the loss at each step."""
    path, losses = descend_fit(lr, steps)
    x, y = fit_data()
    aa, bb = np.meshgrid(np.linspace(-3, 4, 120), np.linspace(-4, 4, 120))
    L = ((y[None, None, :] - (aa[..., None] * x + bb[..., None])) ** 2).mean(-1)
    fig, axes = canvas(8.8, 3.9, cols=2)
    axes[0].contourf(aa, bb, np.log(L), levels=14, cmap=SEQUENTIAL)
    axes[0].plot(*np.clip(path, [-3, -4], [4, 4]).T, color=ORANGE, marker="o", markersize=3.5, linewidth=1.1)
    a_best, b_best, _ = best_line()
    axes[0].scatter([a_best], [b_best], marker="*", s=130, color=AQUA, zorder=4, label="best line")
    axes[0].grid(False)
    axes[0].set(xlabel="knob a", ylabel="knob b", title="Path across the loss landscape")
    axes[0].legend(loc="lower right")
    shown = np.minimum(losses, 60)
    axes[1].plot(shown, color=BLUE)
    axes[1].set(xlabel="step", ylabel="loss (average squared gap)", ylim=(0, min(losses[0] * 1.05, 60)),
                title=f"learning rate {lr:.2f}: final loss {losses[-1]:.2f}" if np.isfinite(losses[-1]) else "diverged")
    return fig


# --- 8. Basis, rank and superposition -----------------------------------------------------------

def basis_chart(angle=30.0):
    """The same arrow described in the usual axes and in a turned set of axes."""
    t = np.radians(angle)
    e1, e2 = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)])
    v = np.array([2.0, 1.5])
    fig, ax = canvas(5.6, 4.8)
    plane(ax, 3.5)
    arrow(ax, v, INK, "v")
    arrow(ax, 3 * e1, BLUE, dashed=True)
    arrow(ax, 3 * e2, ORANGE, dashed=True)
    ax.text(*(3.35 * e1), "axis 1", color=BLUE, fontsize=9, ha="center")
    ax.text(*(3.35 * e2), "axis 2", color=ORANGE, fontsize=9, ha="center")
    ax.set(title=f"v = [2.0, 1.5] in the usual axes\nbut [{v @ e1:.2f}, {v @ e2:.2f}] in the turned axes")
    ax.title.set_fontsize(9)
    return fig


def structured_matrix(size=24, seed=3):
    """A matrix built from three simple patterns plus a little noise, so low rank is a good summary."""
    rng = np.random.default_rng(seed)
    i = np.arange(size)
    p1 = np.outer(np.sin(i / 3), np.cos(i / 4))
    p2 = np.outer(np.exp(-((i - 6) ** 2) / 20), np.exp(-((i - 16) ** 2) / 30)) * 2
    p3 = np.outer(np.where(i > 12, 1.0, -1.0), np.where(i % 6 < 3, 1.0, -1.0)) * 0.6
    return p1 + p2 + p3 + 0.05 * rng.normal(size=(size, size))


def lowrank_chart(k=1):
    """Keep only the k strongest directions of a matrix. Three are enough here."""
    M = structured_matrix()
    U_, s, Vt = np.linalg.svd(M)
    k = int(k)
    approx = (U_[:, :k] * s[:k]) @ Vt[:k]
    fig, axes = canvas(11.0, 3.4, cols=3)
    limit = np.abs(M).max()
    for ax, mat, title in ((axes[0], M, "the matrix"), (axes[1], approx, f"keeping the {k} strongest direction(s)")):
        ax.imshow(mat, cmap=DIVERGING, vmin=-limit, vmax=limit)
        ax.set_title(title)
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
    axes[2].bar(range(1, 9), s[:8], color=[ORANGE if j < k else BLUE for j in range(8)])
    axes[2].set(title="strength of each direction", xlabel="direction number", ylabel="singular value")
    return fig


FEATURE_ANGLES = np.radians(90 + 72 * np.arange(5))
FEATURE_DIRS = np.stack([np.cos(FEATURE_ANGLES), np.sin(FEATURE_ANGLES)], 1)
FEATURE_NAMES = ["F1", "F2", "F3", "F4", "F5"]


def superposition_chart(f1=1.0, f2=0.0, f3=0.0, f4=0.0, f5=0.0):
    """Five features squeezed into 2 dimensions. Switch some on, then read them back with dot products."""
    on = np.array([f1, f2, f3, f4, f5])
    vec = on @ FEATURE_DIRS
    readout = FEATURE_DIRS @ vec
    fig, axes = canvas(9.0, 4.0, cols=2)
    ax = axes[0]
    plane(ax, 3)
    for k, (d, name) in enumerate(zip(FEATURE_DIRS, FEATURE_NAMES)):
        arrow(ax, d * 1.0, SERIES_COLOURS[k], name)
    if np.linalg.norm(vec) > 1e-9:
        arrow(ax, vec, INK, "stored vector")
    ax.set(title="Five features, two dimensions")
    pos = np.arange(5)
    axes[1].bar(pos - 0.2, on, 0.38, color=MUTED, alpha=0.5, label="really on")
    axes[1].bar(pos + 0.2, readout, 0.38, color=ORANGE, label="read back (dot product)")
    axes[1].axhline(0, color=MUTED, linewidth=0.8)
    axes[1].set_xticks(pos, FEATURE_NAMES)
    axes[1].set(ylim=(-1, 3.2), title="What you read vs what is really there")
    axes[1].legend(loc="upper right")
    return fig


SERIES_COLOURS = [BLUE, ORANGE, AQUA, RED, MUTED]
