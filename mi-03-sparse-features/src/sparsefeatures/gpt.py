"""GPT-2 small helpers: get activations at one layer, splice edited ones back in, generate."""

import torch
from transformers import AutoTokenizer, GPT2LMHeadModel

LAYER = 8                    # we read the residual stream going INTO block 8
D_MODEL = 768
CONTEXT = 128


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_gpt2():
    tok = AutoTokenizer.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2").to(device()).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def _hidden_of(args, kwargs):
    return kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]


@torch.no_grad()
def get_acts(model, tokens, layer=LAYER):
    """Residual stream before block `layer`: [batch, pos, 768]. Also returns the logits."""
    store = {}

    def grab(_, args, kwargs):
        store["x"] = _hidden_of(args, kwargs).detach()

    handle = model.transformer.h[layer].register_forward_pre_hook(grab, with_kwargs=True)
    try:
        logits = model(tokens).logits
    finally:
        handle.remove()
    return store["x"], logits


def run_with_edit(model, tokens, edit, layer=LAYER):
    """Run the model, replacing the residual stream before block `layer` by edit(x). Returns logits.

    Gradients flow through the edit if the caller enables them.
    """

    def swap(_, args, kwargs):
        x = edit(_hidden_of(args, kwargs))
        if "hidden_states" in kwargs:
            kwargs["hidden_states"] = x
            return args, kwargs
        return (x,) + tuple(args[1:]), kwargs

    handle = model.transformer.h[layer].register_forward_pre_hook(swap, with_kwargs=True)
    try:
        return model(tokens).logits
    finally:
        handle.remove()


def next_token_loss(logits, tokens):
    return torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                                             tokens[:, 1:].reshape(-1)).item()


@torch.no_grad()
def loss_recovered(model, tokens, sae):
    """How much of the model's ability survives if we pass the activations through the SAE?

    1.0 means no loss at all; 0.0 means as bad as replacing the activations with zeros.
    """
    clean = next_token_loss(model(tokens).logits, tokens)
    spliced = next_token_loss(run_with_edit(model, tokens, lambda x: torch.cat([x[:, :1], sae(x[:, 1:])[0]], 1)), tokens)
    zeroed = next_token_loss(run_with_edit(model, tokens, lambda x: torch.cat([x[:, :1], torch.zeros_like(x[:, 1:])], 1)), tokens)
    return {"clean": clean, "spliced": spliced, "zeroed": zeroed,
            "recovered": (zeroed - spliced) / (zeroed - clean)}


def text_batches(tok, n_tokens, context=CONTEXT, skip_tokens=0):
    """Cut Wikipedia text (wikitext-103) into [n, context] blocks, each starting with <|endoftext|>.

    `skip_tokens` jumps past that many tokens, so training and test text do not overlap.
    The first call downloads about 150 MB; the tokens are cached in data/.
    """
    import numpy as np
    from pathlib import Path
    cache = Path(__file__).resolve().parents[2] / "data" / "wikitext103_gpt2_tokens.npy"
    if cache.exists():
        ids = np.load(cache, mmap_mode="r")
    else:
        from datasets import load_dataset
        rows = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")["text"]
        rows = [r for r in rows if r.strip()][:600_000]
        ids = np.concatenate([np.array(x, dtype=np.uint16) for x in tok(rows)["input_ids"]])
        cache.parent.mkdir(exist_ok=True)
        np.save(cache, ids)
    n_blocks = n_tokens // context
    start = skip_tokens
    flat = np.asarray(ids[start:start + n_blocks * (context - 1)], dtype=np.int64)
    flat = flat[: len(flat) // (context - 1) * (context - 1)].reshape(-1, context - 1)
    eot = np.full((len(flat), 1), tok.eos_token_id)
    return torch.tensor(np.concatenate([eot, flat], 1))


@torch.no_grad()
def feature_acts(model, sae, tokens, batch=64, layer=LAYER):
    """Feature activations for every token: [n_blocks, context, n_features] would be huge, so this
    yields (block_index, f) one batch at a time with f of shape [batch, context, n_features]."""
    dev = device()
    for i in range(0, len(tokens), batch):
        chunk = tokens[i:i + batch].to(dev)
        x, _ = get_acts(model, chunk, layer)
        yield i, sae.encode(x)


@torch.no_grad()
def generate(model, tok, prompt, max_new=40, edit=None, layer=LAYER, seed=0):
    """Greedy-ish generation (sampling, temperature 0.7), optionally with an edit applied at `layer`
    to the residual stream at every step."""
    g = torch.Generator(device=device()).manual_seed(seed)
    ids = tok(prompt, return_tensors="pt").input_ids.to(device())
    for _ in range(max_new):
        logits = run_with_edit(model, ids, edit, layer) if edit else model(ids).logits
        probs = torch.softmax(logits[0, -1] / 0.7, -1)
        nxt = torch.multinomial(probs, 1, generator=g)
        ids = torch.cat([ids, nxt[None]], 1)
    return tok.decode(ids[0])
