"""Linear probes: find a concept in the residual stream, then test whether the model uses it."""

import random

import torch

from .lm import blocks, device, encode, first_token, n_layers, _out, residuals

POSITIVE = ["wonderful", "delicious", "excellent", "lovely", "fantastic", "superb", "charming", "brilliant",
            "delightful", "perfect", "amazing", "great", "terrific", "pleasant"]
NEGATIVE = ["terrible", "awful", "disgusting", "horrible", "dreadful", "dismal", "appalling", "dreary",
            "miserable", "poor", "atrocious", "nasty", "lousy", "unpleasant"]
NOUNS = ["meal", "film", "hotel", "concert", "book", "service", "trip", "game", "show", "story"]
TEMPLATE = "The {noun} was {adj}. Overall, the review was"


def sentiment_set(adjectives_pos, adjectives_neg, n=200, seed=0):
    """Prompts ending in 'the review was'. Label 1 = positive wording. Returns (texts, labels)."""
    rng = random.Random(seed)
    texts, labels = [], []
    for _ in range(n):
        label = rng.random() < 0.5
        adj = rng.choice(adjectives_pos if label else adjectives_neg)
        texts.append(TEMPLATE.format(noun=rng.choice(NOUNS), adj=adj))
        labels.append(int(label))
    return texts, torch.tensor(labels)


def last_token_states(model, tok, texts):
    """Residual stream at the final token of each text: [n_layers, n, d_model]."""
    out = []
    for t in texts:
        r, _ = residuals(model, encode(tok, t))
        out.append(r[:, 0, -1])
    return torch.stack(out, dim=1)


@torch.enable_grad()
def train_probe(x, y, steps=300, lr=0.05, weight_decay=1e-3):
    """Logistic regression with plain gradient descent. x: [n, d], y: [n] of 0/1.

    Features are standardised first, so the probe's direction is returned in the original space.
    Returns (direction w [d], bias b, accuracy function).
    """
    mu, sd = x.mean(0), x.std(0) + 1e-6
    z = (x - mu) / sd
    w = torch.zeros(x.shape[1], device=x.device, requires_grad=True)
    b = torch.zeros(1, device=x.device, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=lr, weight_decay=weight_decay)
    yf = y.float().to(x.device)
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z @ w + b, yf)
        loss.backward()
        opt.step()
    w_orig = (w / sd).detach()
    b_orig = (b - (w / sd * mu).sum()).detach()

    def accuracy(xs, ys):
        return (((xs @ w_orig + b_orig) > 0).long().cpu() == ys.cpu()).float().mean().item()

    return w_orig, b_orig, accuracy


def project_out(direction):
    """An edit function: remove the component along `direction` from every residual vector."""
    u = direction / direction.norm()

    def edit(h):
        return h - (h @ u)[..., None] * u

    return edit


def run_edited(model, ids, layer, edit, positions=None):
    """Logits when the residual after block `layer` is replaced by edit(h) (at `positions`, default all)."""
    def hook(_m, _a, out):
        h = _out(out)
        new = edit(h)
        if positions is not None:
            keep = h.clone()
            keep[:, positions] = new[:, positions]
            new = keep
        return new if torch.is_tensor(out) else (new,) + tuple(out[1:])

    handle = blocks(model)[layer].register_forward_hook(hook)
    try:
        with torch.no_grad():
            return model(ids).logits
    finally:
        handle.remove()


def verdict_gap(logits, tok):
    """Model's lean towards positive: logit(' good') - logit(' bad') at the last position."""
    return (logits[0, -1, first_token(tok, "good")] - logits[0, -1, first_token(tok, "bad")]).item()
