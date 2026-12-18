"""A tiny attention-only transformer, written so that nothing is hidden.

It has no MLPs and no LayerNorm. That makes it weaker than a real language
model, but every step is then a matrix multiplication or a softmax, which is
what lets us read the trained weights directly.

Shape letters used in comments:
    B  batch        (how many sequences at once)
    T  time         (position in the sequence)
    H  heads        (attention heads in one layer)
    D  d_model      (width of the residual stream)
    K  d_head       (width inside one head)
    V  vocabulary   (number of different tokens)
"""

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn


@dataclass
class Config:
    n_layers: int = 2
    n_heads: int = 4
    d_model: int = 128
    d_head: int = 32
    n_vocab: int = 64
    n_ctx: int = 64


class Attention(nn.Module):
    """One layer of attention heads. Each head moves information between positions."""

    def __init__(self, cfg: Config):
        super().__init__()
        shape_in = (cfg.n_heads, cfg.d_model, cfg.d_head)
        self.W_Q = nn.Parameter(torch.empty(shape_in))  # what am I looking for?
        self.W_K = nn.Parameter(torch.empty(shape_in))  # what do I offer?
        self.W_V = nn.Parameter(torch.empty(shape_in))  # what do I send if chosen?
        self.W_O = nn.Parameter(torch.empty(cfg.n_heads, cfg.d_head, cfg.d_model))
        for p in self.parameters():
            nn.init.normal_(p, std=cfg.d_model**-0.5)
        self.scale = cfg.d_head**0.5
        mask = torch.triu(torch.ones(cfg.n_ctx, cfg.n_ctx, dtype=torch.bool), diagonal=1)
        self.register_buffer("future", mask, persistent=False)

    def forward(self, query_in, key_in, value_in):
        """Return each head's output [B,T,H,D] and its attention pattern [B,H,T,T].

        All three inputs are normally the same residual stream. They are separate
        arguments so an experiment can change what a head sees through only one
        of its three "doors" (see `door_ablation` in analysis.py).
        """
        q = torch.einsum("btd,hdk->bhtk", query_in, self.W_Q)
        k = torch.einsum("btd,hdk->bhtk", key_in, self.W_K)
        v = torch.einsum("btd,hdk->bhtk", value_in, self.W_V)

        T = query_in.shape[1]
        scores = q @ k.transpose(-1, -2) / self.scale  # [B,H,T,T]
        scores = scores.masked_fill(self.future[:T, :T], float("-inf"))
        pattern = scores.softmax(dim=-1)  # each row sums to 1

        mixed = pattern @ v  # [B,H,T,K]
        return torch.einsum("bhtk,hkd->bthd", mixed, self.W_O), pattern


class AttentionOnlyTransformer(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.W_E = nn.Parameter(torch.randn(cfg.n_vocab, cfg.d_model) * 0.1)  # token -> vector
        self.W_pos = nn.Parameter(torch.randn(cfg.n_ctx, cfg.d_model) * 0.1)  # position -> vector
        self.layers = nn.ModuleList(Attention(cfg) for _ in range(cfg.n_layers))
        self.W_U = nn.Parameter(torch.randn(cfg.d_model, cfg.n_vocab) * 0.1)  # vector -> token scores

    def forward(self, tokens, ablate=None, cache=None):
        """Turn tokens [B,T] into next-token scores (logits) [B,T,V].

        ablate: {(layer, head): replacement}. Swaps that head's output for the
                given tensor, which must broadcast to [B,T,D]. Pass 0.0 for zeros.
        cache:  an empty dict to fill with the intermediate values.
        """
        resid = self.W_E[tokens] + self.W_pos[: tokens.shape[1]]
        if cache is not None:
            cache["embed"] = resid
        for i, layer in enumerate(self.layers):
            head_out, pattern = layer(resid, resid, resid)
            for (a_layer, a_head), replacement in (ablate or {}).items():
                if a_layer == i:
                    head_out = head_out.clone()
                    head_out[:, :, a_head] = replacement
            if cache is not None:
                cache[f"pattern{i}"] = pattern
                cache[f"head_out{i}"] = head_out
            resid = resid + head_out.sum(dim=2)  # heads ADD to the stream
        if cache is not None:
            cache["resid_final"] = resid
        return resid @ self.W_U


def save_model(model, path, **extra):
    torch.save({"config": asdict(model.cfg), "state": model.state_dict(), **extra}, path)


def load_model(path, device="cpu"):
    data = torch.load(path, map_location=device, weights_only=True)
    model = AttentionOnlyTransformer(Config(**data["config"])).to(device)
    model.load_state_dict(data["state"])
    return model.eval()
