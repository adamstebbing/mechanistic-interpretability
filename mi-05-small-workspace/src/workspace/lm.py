"""Model access for Qwen-style decoders (`model.model.layers`).

"Layer l" always means the residual stream *after* block l, before the final norm. The last layer is what
the unembedding sees (after the final norm). Two sizes of one family are used:

    small  Qwen2.5-0.5B-Instruct   24 layers, d = 896    (we fit its Jacobian lens ourselves)
    large  Qwen2.5-1.5B-Instruct   28 layers, d = 1536   (the authors' published lens)
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = {
    "small": "Qwen/Qwen2.5-0.5B-Instruct",
    "large": "Qwen/Qwen2.5-1.5B-Instruct",
}


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def load(key="large", dtype=None):
    """Load a model by size key ("small" / "large") or Hugging Face name. fp16 on GPU, fp32 on CPU."""
    name = MODELS.get(key, key)
    if dtype is None:
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device()).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def blocks(model):
    return model.model.layers


def final_norm(model):
    return model.model.norm


def n_layers(model):
    return len(blocks(model))


def _out(output):
    return output if torch.is_tensor(output) else output[0]


def default_band(model, lo=0.3, hi=0.7):
    """The mid-network layers where the workspace is read (a contiguous range). Notebook 1 checks this choice."""
    L = n_layers(model)
    return list(range(round(lo * L), round(hi * L) + 1))


@torch.no_grad()
def residuals(model, ids):
    """Residual stream after every block: [n_layers, batch, pos, d_model]; also returns the logits."""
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
    """Residual vectors [..., d_model] -> vocabulary logits, the way the model's last step does."""
    return model.lm_head(final_norm(model)(h))


def encode(tok, text):
    return tok(text, return_tensors="pt").input_ids.to(device())


def chat(tok, user, assistant_prefix="", system=None):
    """A chat-formatted prompt string that ends where the assistant's answer begins."""
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return text + assistant_prefix


def word_token(tok, word, space=True):
    """First token id of ' word' (or 'word'), and whether the word is a single token."""
    ids = tok((" " if space else "") + word, add_special_tokens=False).input_ids
    return ids[0], len(ids) == 1


def rank_of(logits, token_id):
    """Rank of a token among the vocabulary logits (1 = top)."""
    return int((logits > logits[token_id]).sum().item()) + 1


def top_words(tok, logits, k=5):
    return [tok.decode([i]) for i in logits.topk(k).indices.tolist()]
