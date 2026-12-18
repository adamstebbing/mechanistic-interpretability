"""The interpretability tools: measure heads, break heads, read weights."""

import torch
import torch.nn.functional as F

from .data import prediction_masks


# ---------- How well does the model predict? ----------

def token_losses(logits, tokens):
    """Loss for each prediction, [B, T-1]. Lower is better; 0 is certainty."""
    logp = logits[:, :-1].log_softmax(-1)
    return -logp.gather(-1, tokens[:, 1:, None])[..., 0]


def split_loss(logits, tokens, periods):
    """Average loss on (the first copy, the repeated part)."""
    losses = token_losses(logits, tokens).detach()
    first, repeat = prediction_masks(tokens, periods)
    return float(losses[first].mean()), float(losses[repeat].mean())


# ---------- Where do heads look? ----------

def previous_token_scores(pattern):
    """Average attention each head pays to the position just before, [H]."""
    return pattern.diagonal(offset=-1, dim1=-2, dim2=-1).mean(dim=(0, 2))


def induction_scores(pattern, periods):
    """Average attention each head pays to induction targets, [H].

    At position t the current token also appeared at t-P, t-2P, and so on. The
    tokens worth copying come right after those, at t-P+1, t-2P+1, ... We add up
    the attention on all of them, then average over positions t >= P.
    """
    T = pattern.shape[-1]
    t = torch.arange(T, device=pattern.device)
    gap = t[:, None] + 1 - t[None, :]  # from position t (row) to source s (column)
    # s >= 1 because the matching earlier token, at s-1, has to exist.
    is_target = (gap[None] % periods[:, None, None] == 0) & (gap > 0) & (t >= 1)
    attn = (pattern * is_target[:, None]).sum(-1)  # [B,H,T]
    valid = t[None] >= periods[:, None]
    return (attn * valid[:, None]).sum(dim=(0, 2)) / valid.sum()


@torch.no_grad()
def head_scores(model, tokens, periods):
    """Both scores for every head, as two [layers, heads] tensors."""
    cache = {}
    model(tokens, cache=cache)
    patterns = [cache[f"pattern{i}"] for i in range(model.cfg.n_layers)]
    prev = torch.stack([previous_token_scores(p) for p in patterns])
    ind = torch.stack([induction_scores(p, periods) for p in patterns])
    return prev.cpu(), ind.cpu()


# ---------- What happens if we break a head? ----------

def mean_output(cache, layer, head):
    """A head's average output over the batch at each position, [T,D].

    Replacing a head with its average removes what it says about THIS sequence
    while keeping its constant background contribution.
    """
    return cache[f"head_out{layer}"][:, :, head].mean(0)


@torch.no_grad()
def ablate_each_head(model, tokens, periods):
    """Rise in (first copy, repeated part) loss when each head is mean-ablated.

    Returns two [layers, heads] tensors. Bigger means the head mattered more.
    """
    cfg = model.cfg
    cache = {}
    base_first, base_repeat = split_loss(model(tokens, cache=cache), tokens, periods)
    d_first, d_repeat = torch.zeros(2, cfg.n_layers, cfg.n_heads)
    for layer in range(cfg.n_layers):
        for head in range(cfg.n_heads):
            logits = model(tokens, ablate={(layer, head): mean_output(cache, layer, head)})
            first, repeat = split_loss(logits, tokens, periods)
            d_first[layer, head] = first - base_first
            d_repeat[layer, head] = repeat - base_repeat
    return d_first, d_repeat


@torch.no_grad()
def door_ablation(model, tokens, periods, source_head, doors=("key",)):
    """Hide one layer-0 head from layer 1, but only through the chosen "doors".

    Layer-1 heads read the stream three ways: to form queries, keys and values.
    We mean-ablate `source_head` for the chosen ones and leave the others, and
    the direct route to the output, untouched. If loss on the repeated part jumps
    for doors=("key",) alone, layer 1 relies on that head to build its keys.

    Returns (first copy loss, repeated loss, layer-1 pattern).
    """
    if model.cfg.n_layers != 2:
        raise ValueError("This experiment needs a 2-layer model.")
    if isinstance(doors, str) or not set(doors) <= {"query", "key", "value"}:
        raise ValueError("doors must be a tuple drawn from 'query', 'key' and 'value'")
    cache = {}
    model(tokens, cache=cache)
    out0 = cache["head_out0"]
    resid = cache["embed"] + out0.sum(2)
    hidden = resid - out0[:, :, source_head] + mean_output(cache, 0, source_head)
    inputs = {d: (hidden if d in doors else resid) for d in ("query", "key", "value")}
    out1, pattern = model.layers[1](inputs["query"], inputs["key"], inputs["value"])
    first, repeat = split_loss((resid + out1.sum(2)) @ model.W_U, tokens, periods)
    return first, repeat, pattern


# ---------- What do the weights say? (no data needed) ----------

@torch.no_grad()
def ov_circuit(model, layer, head):
    """[V,V]: if this head attends to token `row`, how much does it raise each
    output token `column`? A strong diagonal means "whatever I look at, predict it".
    """
    a = model.layers[layer]
    m = model.W_E @ a.W_V[head] @ a.W_O[head] @ model.W_U
    return (m - m.mean(dim=-1, keepdim=True)).cpu()  # softmax ignores per-row shifts


@torch.no_grad()
def induction_qk_circuit(model, source_head, induction_head):
    """[V,V]: current token `row` vs. the token BEFORE a candidate position `column`.

    The query comes straight from the current token. The key comes from what the
    previous-token head wrote there, namely "the token before me was ...". A
    strong diagonal means "attend where the previous token matches my token".
    """
    prev, ind = model.layers[0], model.layers[1]
    query = model.W_E @ ind.W_Q[induction_head]
    key = model.W_E @ prev.W_V[source_head] @ prev.W_O[source_head] @ ind.W_K[induction_head]
    m = query @ key.T / ind.scale
    return (m - m.mean(dim=-1, keepdim=True)).cpu()


def diagonal_win_rate(matrix):
    """Fraction of rows whose largest entry is on the diagonal. Chance is 1/V."""
    return float((matrix.argmax(-1) == torch.arange(len(matrix))).float().mean())


# ---------- Export for the website ----------

def rounded(tensor, digits=4):
    """Tensor -> nested lists of short numbers, ready for json.dump."""
    if isinstance(tensor, torch.Tensor):
        tensor = tensor.tolist()
    if isinstance(tensor, list):
        return [rounded(x, digits) for x in tensor]
    return round(tensor, digits)


def cross_entropy(logits, tokens):
    """The training loss: average surprise over every next-token prediction."""
    return F.cross_entropy(logits[:, :-1].flatten(0, 1), tokens[:, 1:].flatten())
