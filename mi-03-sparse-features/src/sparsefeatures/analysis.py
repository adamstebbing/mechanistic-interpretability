"""Reading SAE features: where they fire, what they mean, and what they do when pushed."""

import html

import torch
from IPython.display import HTML, display

from . import gpt


@torch.no_grad()
def feature_columns(model, sae, tokens, features, batch=64):
    """Activations of the chosen features everywhere: [n_blocks, context, len(features)]."""
    dev = gpt.device()
    out = []
    for i in range(0, len(tokens), batch):
        x, _ = gpt.get_acts(model, tokens[i:i + batch].to(dev))
        out.append(sae.encode(x)[..., features].cpu())
    return torch.cat(out)


@torch.no_grad()
def firing_stats(model, sae, tokens, batch=64):
    """For every feature: the fraction of tokens it fires on, and its biggest activation."""
    dev = gpt.device()
    n_features = sae.W_dec.shape[0]
    count = torch.zeros(n_features, device=dev)
    peak = torch.zeros(n_features, device=dev)
    total = 0
    for i in range(0, len(tokens), batch):
        x, _ = gpt.get_acts(model, tokens[i:i + batch].to(dev))
        f = sae.encode(x[:, 1:]).reshape(-1, n_features)
        count += (f > 0).sum(0)
        peak = torch.maximum(peak, f.max(0).values)
        total += len(f)
    return (count / total).cpu(), peak.cpu()


def top_examples(tok, tokens, acts, k=8, window=10):
    """The k strongest activations of one feature: (activation, text before, the token, text after)."""
    acts = acts.clone()
    acts[:, 0] = 0
    top = acts.flatten().topk(k)
    rows = []
    for value, flat in zip(top.values, top.indices):
        b, p = divmod(flat.item(), acts.shape[1])
        ids = tokens[b].tolist()
        rows.append((value.item(), tok.decode(ids[max(0, p - window):p]), tok.decode(ids[p]),
                     tok.decode(ids[p + 1:p + 4])))
    return rows


def show_examples(rows):
    """Display top examples with the firing token highlighted."""
    lines = []
    for value, before, here, after in rows:
        lines.append(f"<tr><td style='text-align:right;color:#666'>{value:.1f}</td>"
                     f"<td style='white-space:pre-wrap'>{html.escape(before)}"
                     f"<mark style='background:#f47230;color:white'>{html.escape(here)}</mark>"
                     f"{html.escape(after)}</td></tr>")
    display(HTML("<table>" + "".join(lines) + "</table>"))


@torch.no_grad()
def fires_on(model, tok, sae, feature, texts):
    """For each text: the feature's strongest activation, and the token where it happened."""
    dev = gpt.device()
    results = []
    for text in texts:
        ids = tok(text, return_tensors="pt").input_ids.to(dev)
        ids = torch.cat([torch.full((1, 1), tok.eos_token_id, device=dev), ids], 1)
        x, _ = gpt.get_acts(model, ids)
        f = sae.encode(x)[0, 1:, feature]
        j = int(f.argmax())
        results.append((f[j].item(), tok.decode(ids[0, 1 + j])))
    return results


def label_score(model, tok, sae, feature, should_fire, should_not, threshold=None):
    """Test a label: texts it applies to should score higher than texts it does not.

    Returns the fraction of (positive, negative) pairs where the positive scores higher
    (1.0 = perfect separation, 0.5 = the label tells you nothing).
    """
    pos = [a for a, _ in fires_on(model, tok, sae, feature, should_fire)]
    neg = [a for a, _ in fires_on(model, tok, sae, feature, should_not)]
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg)), pos, neg


def push(sae, feature, strength):
    """An edit for gpt.run_with_edit / gpt.generate: add `strength` times the feature's direction."""
    direction = sae.W_dec[feature].detach() / sae.input_scale

    def edit(x):
        return x + strength * direction
    return edit


def sample_examples(tok, tokens, acts, low, high, k=8, window=10, seed=0):
    """Random examples whose activation is between `low` and `high` times the feature's maximum.

    Top examples are the best case. Weaker ones show what the feature does most of the time.
    """
    acts = acts.clone()
    acts[:, 0] = 0
    peak = acts.max()
    hits = ((acts >= low * peak) & (acts <= high * peak)).nonzero()
    if len(hits) == 0:
        return []
    g = torch.Generator().manual_seed(seed)
    chosen = hits[torch.randperm(len(hits), generator=g)[:k]]
    rows = []
    for b, p in chosen.tolist():
        ids = tokens[b].tolist()
        rows.append((acts[b, p].item(), tok.decode(ids[max(0, p - window):p]), tok.decode(ids[p]), tok.decode(ids[p + 1:p + 4])))
    return rows
