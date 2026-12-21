"""The logit lens, and a table that works for any lens matrix (identity = plain logit lens)."""

import torch

from .lm import encode, n_layers, rank_of, residuals, top_words, unembed


@torch.no_grad()
def lens_table(model, tok, prompt, position=-1, J=None, k=3, target=None):
    """What each layer 'would say' at one position.

    J: None for the plain logit lens, or a [n_layers - 1, d, d] stack of lens matrices (J-lens).
    Returns a list of dicts, one per layer: top words, and the rank of `target` (a token id) if given.
    """
    r, logits = residuals(model, encode(tok, prompt))
    rows = []
    for l in range(n_layers(model)):
        h = r[l, 0, position]
        if J is not None and l < len(J):
            h = h @ J[l].T.to(h.device, h.dtype)
        lg = unembed(model, h)
        row = {"layer": l, "top": top_words(tok, lg, k)}
        if target is not None:
            row["rank"] = rank_of(lg, target)
        rows.append(row)
    return rows


@torch.no_grad()
def rank_curve(model, tok, prompt, target, position=-1, J=None):
    """Rank of one token at every layer (1 = the lens's top word). Lower is better."""
    return [row["rank"] for row in lens_table(model, tok, prompt, position, J, k=1, target=target)]
