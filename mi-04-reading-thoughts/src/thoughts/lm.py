"""Model access: load a decoder, read the residual stream after every block, decode a vector to words.

Everything here works on any Hugging Face decoder with `model.model.layers` (Qwen, Llama, Gemma)
or `model.transformer.h` (GPT-2). "Layer l" always means the residual stream *after* block l, before
the final norm. The last layer is what the unembedding sees (after the final norm).
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

GPT2 = "openai-community/gpt2"
CHAT = "Qwen/Qwen2.5-1.5B-Instruct"


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def load(name=GPT2, dtype=torch.float32):
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device()).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def blocks(model):
    return model.transformer.h if hasattr(model, "transformer") else model.model.layers


def final_norm(model):
    return model.transformer.ln_f if hasattr(model, "transformer") else model.model.norm


def n_layers(model):
    return len(blocks(model))


def _out(output):
    return output if torch.is_tensor(output) else output[0]


@torch.no_grad()
def residuals(model, ids):
    """Residual stream after every block: [n_layers, batch, pos, d_model]. Also returns the logits."""
    store, handles = {}, []
    for i, b in enumerate(blocks(model)):
        handles.append(b.register_forward_hook(lambda _m, _a, out, i=i: store.__setitem__(i, _out(out).detach())))
    try:
        logits = model(ids).logits
    finally:
        for h in handles:
            h.remove()
    return torch.stack([store[i] for i in range(n_layers(model))]), logits


def unembed(model, h):
    """Turn residual vectors [..., d_model] into vocabulary logits, the way the model's last step does."""
    return model.lm_head(final_norm(model)(h))


def encode(tok, text):
    return tok(text, return_tensors="pt").input_ids.to(device())


def top_words(tok, logits, k=5):
    return [tok.decode([i]) for i in logits.topk(k).indices.tolist()]


def rank_of(logits, token_id):
    """Rank of a token among all vocabulary logits (1 = top)."""
    return int((logits > logits[token_id]).sum().item()) + 1


def first_token(tok, word):
    """The single token id for ' word' (with a leading space, as mid-sentence words have)."""
    ids = tok(" " + word).input_ids
    return ids[0]
