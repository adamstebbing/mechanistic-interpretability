"""Fitting a Jacobian lens (J-lens) from scratch. The same estimator as project 4, which matched the published GPT-2 lens.

Idea: nudge the residual stream at layer l and ask how the *final* residual stream moves. Average that
answer over lots of ordinary text and you get one matrix per layer, J_l. Then

    lens_l(h) = unembed(J_l @ h)

reads a layer-l state in the language of the output, without the model having to say anything.

Estimator (matches the published one): for each output dimension i, put a cotangent of 1 on dimension i
of the final residual at every target position, backpropagate, and read the gradient at every source
position p. That gradient is the sum over later positions p' >= p of d h_final[p'] / d h_l[p]. Average
over source positions (skipping the first few, which act as attention sinks). One backward pass gives the
gradient at *every* layer at once.
"""

from pathlib import Path

import torch

from .lm import blocks, device, n_layers, _out

SKIP_FIRST = 16


def valid_positions(seq_len, skip_first=SKIP_FIRST):
    mask = torch.zeros(seq_len, dtype=torch.bool)
    mask[skip_first:seq_len - 1] = True
    return mask


def jacobians_for_block(model, ids, dim_batch=16, skip_first=SKIP_FIRST):
    """Per-layer Jacobian estimate for ONE prompt (ids: [1, seq]). Returns [n_layers - 1, d, d]."""
    L = n_layers(model)
    seq = ids.shape[1]
    d = model.config.hidden_size
    mask = valid_positions(seq, skip_first).to(ids.device)
    store, handles = {}, []

    def grab(i):
        def hook(_m, _a, out):
            t = _out(out)
            t.retain_grad()
            store[i] = t
        return hook

    for i, b in enumerate(blocks(model)):
        handles.append(b.register_forward_hook(grab(i)))
    # The graph needs a root that requires grad: make the embedding output one.
    emb = model.get_input_embeddings()
    root = emb(ids.expand(dim_batch, -1)).detach().requires_grad_(True)
    try:
        J = torch.zeros(L - 1, d, d, device=ids.device)
        with torch.enable_grad():
            model.model(inputs_embeds=root)      # the base model: skips the huge vocabulary layer, which is not needed
            final = store[L - 1]
            for start in range(0, d, dim_batch):
                for t in store.values():
                    t.grad = None
                n = min(dim_batch, d - start)
                cot = torch.zeros_like(final)
                for b in range(n):
                    cot[b, mask, start + b] = 1.0
                final.backward(cot, retain_graph=start + dim_batch < d)
                for l in range(L - 1):
                    g = store[l].grad[:n][:, mask, :].mean(dim=1)          # [n, d]: rows start..start+n of J_l
                    J[l, start:start + n] = g
    finally:
        for h in handles:
            h.remove()
    return J


def fit(model, token_blocks, dim_batch=16, skip_first=SKIP_FIRST, progress=None):
    """Average `jacobians_for_block` over many prompts. token_blocks: [n, seq] tensor of ids."""
    total = None
    for k in range(len(token_blocks)):
        ids = token_blocks[k:k + 1].to(device())
        J = jacobians_for_block(model, ids, dim_batch, skip_first)
        total = J if total is None else total + J
        if progress:
            progress(k + 1, len(token_blocks), total / (k + 1))
    return total / len(token_blocks)


def save(J, path):
    """J: [n_layers - 1, d, d]. Saved in the same layout as the published lenses ({"J": {layer: matrix}})."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"J": {l: J[l].cpu().half() for l in range(len(J))}, "d_model": J.shape[-1], "n_prompts": None}, path)
