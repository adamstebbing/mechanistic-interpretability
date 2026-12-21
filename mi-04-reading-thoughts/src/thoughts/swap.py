"""Swap one concept for another inside the model.

The lens gives each concept a direction in layer-l space: the direction whose lens read-out most increases
the concept word's logit. For a word t that is v_t = J_l^T u_t, where u_t is t's row of the unembedding.
(We ignore the final norm's rescaling, which only changes lengths a little.)

swap(h, A -> B) takes the amount of h that lies along A and puts the same amount along B:
    h' = h - c * a_hat + c * b_hat,   c = h . a_hat
"""

import torch

from .lm import blocks, first_token, _out
from .probes import run_edited


def concept_direction(model, tok, J_l, word):
    """Unit vector in layer-l space that the lens reads as `word`."""
    u = model.lm_head.weight[first_token(tok, word)].float()
    v = J_l.to(u.device).float().T @ u
    return v / v.norm()


def swap_edit(a_hat, b_hat, strength=1.0):
    def edit(h):
        c = (h @ a_hat)[..., None]
        return h - strength * c * a_hat + strength * c * b_hat
    return edit


def next_word_probs(model, tok, ids, layer, edit, positions, words):
    """Probability of each word as the next token after an edit at (layer, positions)."""
    logits = run_edited(model, ids, layer, edit, positions) if edit else model(ids).logits
    p = torch.softmax(logits[0, -1].float(), -1)
    return {w: p[first_token(tok, w)].item() for w in words}
