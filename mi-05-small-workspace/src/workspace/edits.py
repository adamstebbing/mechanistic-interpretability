"""Editing the residual stream during a forward pass, and the two edits used in this project.

* swap:  take the amount of the state that lies along concept A's lens direction and put it along B's.
* ablate: remove a whole subspace of directions.

An edit is a function h -> h' on residual vectors. `run_edited` applies one edit per layer, after that
layer's block, at the chosen positions (default: every position).
"""

import torch

from .lm import _out, blocks, final_norm


@torch.no_grad()
def run_edited(model, ids, edits, positions=None):
    """Logits [1, pos, vocab] when the residual after block l is replaced by edits[l](h). edits: {layer: fn}.

    Default: every position except the first. In Qwen the first token is an "attention sink" whose residual
    stream carries a few enormous numbers the model needs to work at all (the lens fit skips it too), so
    editing it would break the model whatever the edit means. Pass `positions` to choose exactly.
    """
    if positions is None:
        positions = slice(1, None)
    handles = []

    def make(fn):
        def hook(_m, _a, out):
            h = _out(out)
            new = fn(h.float()).to(h.dtype)
            keep = h.clone()
            keep[:, positions] = new[:, positions]
            new = keep
            return new if torch.is_tensor(out) else (new,) + tuple(out[1:])
        return hook

    for l, fn in edits.items():
        handles.append(blocks(model)[l].register_forward_hook(make(fn)))
    try:
        return model(ids).logits
    finally:
        for h in handles:
            h.remove()


def lens_direction(model, J_l, token_id):
    """Unit vector in layer-l space that the lens reads as this token.

    The lens reads h as unembed(J h) = lm_head(norm(J h)). Up to the norm's overall scale, the logit of token t
    changes fastest along v_t = J^T (g * u_t), with u_t the token's unembedding row and g the final norm's
    per-dimension weights. (Project 4 dropped g because GPT-2's LayerNorm is gentler; Qwen's RMSNorm is not.)
    """
    u = model.lm_head.weight[token_id].float()
    g = final_norm(model).weight.float()
    v = J_l.T @ (g * u)
    return v / v.norm()


def swap_edit(a_hat, b_hat, strength=1.0):
    """h' = h - s (h.a) a + s (h.a) b: move the A-component of every vector to B."""
    def edit(h):
        c = (h @ a_hat)[..., None]
        return h - strength * c * a_hat + strength * c * b_hat
    return edit


def swap_edits(model, J, band, token_a, token_b, strength=1.0, b_override=None):
    """One swap edit per band layer. `b_override` {layer: unit vector} replaces B's direction (for controls)."""
    out = {}
    for l in band:
        a = lens_direction(model, J[l], token_a)
        b = b_override[l] if b_override is not None else lens_direction(model, J[l], token_b)
        out[l] = swap_edit(a, b, strength)
    return out


def random_directions(band, d, device, seed):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return {l: torch.nn.functional.normalize(torch.randn(d, generator=gen), dim=0).to(device) for l in band}


def ablate_edit(Q):
    """Remove the span of the orthonormal columns of Q [d, k] from every vector."""
    def edit(h):
        return h - (h @ Q) @ Q.T
    return edit
