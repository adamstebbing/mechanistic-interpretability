"""The interpretability tools: attribute, patch, approximate, and test a circuit."""

import torch

from .model import N_HEADS, N_LAYERS

RESID = "blocks.{}.hook_resid_pre"
Z = "blocks.{}.attn.hook_z"
PATTERN = "blocks.{}.attn.hook_pattern"
Q, K, V = "blocks.{}.attn.hook_q", "blocks.{}.attn.hook_k", "blocks.{}.attn.hook_v"
MLP_OUT = "blocks.{}.hook_mlp_out"


# ---------- The metric ----------

def logit_diff(logits, io, s, mean=True):
    """Logit of the right name minus logit of the repeated name, at the last position."""
    rows = torch.arange(len(io))
    d = logits[rows, -1, io] - logits[rows, -1, s]
    return d.mean() if mean else d


def recovery(value, clean_value, corrupt_value):
    """0 means "as bad as the corrupted run", 1 means "as good as the clean run"."""
    return (value - corrupt_value) / (clean_value - corrupt_value)


# ---------- Logit attribution ----------

def answer_direction(model, io, s):
    """For each prompt, the unembedding direction that pushes right-name up and repeated-name down. [B, d_model]"""
    return (model.W_U.T[io] - model.W_U.T[s])


def layernorm_view(resid, scale):
    """What the final LayerNorm does to a residual vector: centre it, then divide by `scale`."""
    return (resid - resid.mean(-1, keepdim=True)) / scale


def direct_logit_attribution(model, cache, batch):
    """Split the logit difference into what each part of the model writes straight to the answer.

    Returns a dict of tensors averaged over the batch:
      "heads"  [12, 12]   each head's direct effect
      "mlps"   [12]       each MLP's direct effect
      "embed"  scalar     token + position embeddings
      "bias"   scalar     everything left over (bias terms)
      "total"  scalar     the logit difference itself (the parts above add up to this)

    The final LayerNorm divides by one number per prompt (`scale`), so we divide each
    part by it before measuring against the answer direction. That is what makes the
    parts add up exactly.
    """
    direction = answer_direction(model, batch.io, batch.s)               # [B, d]
    scale = cache["ln_final.hook_scale"][:, -1]                          # [B, 1]

    def contribution(vec):   # vec [B, ..., d] at last position
        centred = vec - vec.mean(-1, keepdim=True)
        return torch.einsum("b...d,bd->b...", centred / scale.view(-1, *[1] * (vec.dim() - 2), 1), direction)

    heads = torch.stack([contribution(cache[f"blocks.{l}.attn.hook_result"][:, -1]) for l in range(N_LAYERS)], 1)
    mlps = torch.stack([contribution(cache[MLP_OUT.format(l)][:, -1]) for l in range(N_LAYERS)], 1)
    embed = contribution(cache["hook_embed"][:, -1] + cache["hook_pos_embed"][:, -1])
    final = cache[f"blocks.{N_LAYERS - 1}.hook_resid_post"][:, -1]
    total = (contribution(final) + (model.b_U[batch.io] - model.b_U[batch.s]))
    bias = total - heads.sum((1, 2)) - mlps.sum(1) - embed
    return {"heads": heads.mean(0), "mlps": mlps.mean(0), "embed": embed.mean(), "bias": bias.mean(),
            "total": total.mean()}


# ---------- Activation patching ----------

def run_patched(model, tokens, patches):
    """Run the model, replacing activations as it goes.

    patches: {hook_name: function(activation) -> new activation}
    """
    hooks = [(name, (lambda act, hook, fn=fn: fn(act))) for name, fn in patches.items()]
    return model.run_with_hooks(tokens, fwd_hooks=hooks)


def baselines(model, batch):
    """The two reference points: clean run and corrupted run, with their caches and logit differences."""
    clean_logits, clean_cache = model.run_with_cache(batch.clean)
    corrupt_logits, corrupt_cache = model.run_with_cache(batch.corrupt)
    return {"clean_cache": clean_cache, "corrupt_cache": corrupt_cache,
            "clean": logit_diff(clean_logits, batch.io, batch.s).item(),
            "corrupt": logit_diff(corrupt_logits, batch.io, batch.s).item()}


def patch_residual_grid(model, batch, base):
    """Run the CORRUPTED prompt, but put the clean residual stream back at one (layer, position).

    Returns recovery [12, T]: how much of the clean answer comes back.
    """
    T = batch.clean.shape[1]
    out = torch.zeros(N_LAYERS, T)
    for layer in range(N_LAYERS):
        clean_act = base["clean_cache"][RESID.format(layer)]
        for pos in range(T):
            def fn(act, pos=pos, clean_act=clean_act):
                act = act.clone()
                act[:, pos] = clean_act[:, pos]
                return act
            logits = run_patched(model, batch.corrupt, {RESID.format(layer): fn})
            out[layer, pos] = recovery(logit_diff(logits, batch.io, batch.s).item(), base["clean"], base["corrupt"])
    return out


def patch_heads(model, batch, base, position=-1, direction="denoise"):
    """Patch one attention head's output at one position (None: every position), for every head. Returns [12, 12].

    direction="denoise": corrupted run, with one head's CLEAN output put back (is this head enough?)
    direction="noise":   clean run, with one head's CORRUPTED output put in (is this head needed?)
                         Here the value returned is the *drop*: 1 means the answer is fully destroyed.
    """
    out = torch.zeros(N_LAYERS, N_HEADS)
    if direction == "denoise":
        tokens, source = batch.corrupt, base["clean_cache"]
    else:
        tokens, source = batch.clean, base["corrupt_cache"]
    for layer in range(N_LAYERS):
        for head in range(N_HEADS):
            def fn(act, head=head, layer=layer):
                act = act.clone()
                if position is None:
                    act[:, :, head] = source[Z.format(layer)][:, :, head]
                else:
                    act[:, position, head] = source[Z.format(layer)][:, position, head]
                return act
            value = logit_diff(run_patched(model, tokens, {Z.format(layer): fn}), batch.io, batch.s).item()
            out[layer, head] = (recovery(value, base["clean"], base["corrupt"]) if direction == "denoise"
                                else 1 - recovery(value, base["clean"], base["corrupt"]))
    return out


def attention_to(model, batch, heads, position, remove=(), means=None):
    """Average attention from the last position to `position` for each head in `heads`.

    `position` is a role name ("IO", "S1", "S2") or a plain position number.

    `remove` heads are replaced by their average output first, so you can ask whether
    taking one group away changes where another group looks. Returns a list of floats.
    """
    store = {}
    hooks = []
    for layer in sorted({l for l, _ in heads}):
        def grab(act, hook, layer=layer):
            store[layer] = act
            return act
        hooks.append((PATTERN.format(layer), grab))
    for layer in sorted({l for l, _ in remove}):
        drop = [h for l, h in remove if l == layer]
        def fn(act, hook, layer=layer, drop=drop):
            act = act.clone()
            act[:, :, drop] = means[layer][None, :, drop]
            return act
        hooks.append((Z.format(layer), fn))
    model.run_with_hooks(batch.clean, fwd_hooks=hooks)
    rows = torch.arange(len(batch))
    where = batch.positions[position] if isinstance(position, str) else torch.full((len(batch),), position)
    return [store[l][rows, h, -1, where].mean().item() for l, h in heads]


# ---------- Attribution patching ----------

def attribution_patch(model, batch, base, names_and_shapes):
    """First-order estimate of activation patching, for many places in two passes.

    Patching moves an activation from its corrupted value to its clean value. If the answer
    changes smoothly, the effect is roughly (clean - corrupted) . (slope of the answer with
    respect to that activation), where the slope is measured in the corrupted run. One
    backward pass gives the slope everywhere at once.

    names_and_shapes: list of hook names. Returns {name: estimated recovery, one number per
    entry of the activation (batch dimension already averaged away)}.
    """
    stored = {}

    def grab(name):
        def hook_fn(act, hook):
            act.retain_grad()
            stored[name] = act
            return act
        return hook_fn

    with torch.enable_grad():
        model.reset_hooks()
        # the weights are frozen, so ask the embedding output to track gradients instead
        def need_grad(act, hook):
            return act.detach().requires_grad_(True)
        hooks = [("hook_embed", need_grad)] + [(n, grab(n)) for n in names_and_shapes]
        logits = model.run_with_hooks(batch.corrupt, fwd_hooks=hooks)
        metric = logit_diff(logits, batch.io, batch.s)
        metric.backward()
    scale = 1.0 / (base["clean"] - base["corrupt"])
    out = {}
    for name in names_and_shapes:
        delta = base["clean_cache"][name] - base["corrupt_cache"][name]
        out[name] = (delta * stored[name].grad).sum(0) * scale   # the gradient of the batch mean already holds the 1/B
    return out


def attribution_heads(model, batch, base, position=-1):
    """Attribution-patching estimate for every head's output at one position (None: all positions). [12, 12]"""
    names = [Z.format(l) for l in range(N_LAYERS)]
    est = attribution_patch(model, batch, base, names)       # each [T, 12, d_head]
    if position is None:
        return torch.stack([est[n].sum((0, 2)) for n in names])
    return torch.stack([est[n][position].sum(-1) for n in names])


def attribution_residual(model, batch, base):
    """Attribution-patching estimate for the residual stream at every (layer, position). [12, T]"""
    names = [RESID.format(l) for l in range(N_LAYERS)]
    est = attribution_patch(model, batch, base, names)
    return torch.stack([est[n].sum(-1) for n in names])


# ---------- Testing a circuit ----------

def head_means(model, batch):
    """Average head output (z) over the batch at every position: the "typical" value. {layer: [T, 12, d_head]}"""
    _, cache = model.run_with_cache(batch.clean, names_filter=lambda n: n.endswith("attn.hook_z"))
    return {l: cache[Z.format(l)].mean(0) for l in range(N_LAYERS)}


def run_with_only(model, tokens, keep, means):
    """Replace every head NOT in `keep` with its average output. Keeps MLPs and embeddings."""
    patches = {}
    for layer in range(N_LAYERS):
        drop = [h for h in range(N_HEADS) if (layer, h) not in keep]
        if not drop:
            continue
        def fn(act, layer=layer, drop=drop):
            act = act.clone()
            act[:, :, drop] = means[layer][None, :, drop]
            return act
        patches[Z.format(layer)] = fn
    return run_patched(model, tokens, patches)


def run_without(model, tokens, remove, means):
    """Replace just the heads in `remove` with their average output."""
    keep = {(l, h) for l in range(N_LAYERS) for h in range(N_HEADS)} - set(remove)
    return run_with_only(model, tokens, keep, means)
