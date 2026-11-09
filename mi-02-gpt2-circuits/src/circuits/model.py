"""Load GPT-2 small through TransformerLens 3's TransformerBridge."""

import torch
from transformer_lens.model_bridge import TransformerBridge

N_LAYERS, N_HEADS = 12, 12


def load_gpt2(device="cpu"):
    """GPT-2 small with TransformerLens-style hook names and LayerNorm folded into the weights.

    Folding means LayerNorm's learned scale and shift are absorbed into the next layer's
    weights, leaving only the "centre and rescale" step. That keeps the maths in the
    notebooks simple, and the model's outputs are unchanged.
    """
    model = TransformerBridge.boot_transformers("gpt2", device=device)
    model.enable_compatibility_mode()
    model.set_use_attn_result(True)   # also expose each head's own output, not only the sum
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model
