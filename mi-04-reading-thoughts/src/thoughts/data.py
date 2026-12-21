"""Text for fitting lenses, and small hand-written prompt sets for the experiments."""

import torch


def wikitext_blocks(tok, n_blocks=100, context=128, skip_blocks=0):
    """Plain encyclopedia text (WikiText-2) cut into [n, context] blocks of token ids."""
    from datasets import load_dataset
    rows = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"]
    ids = tok("\n".join(r for r in rows if r.strip()))["input_ids"]
    need = (skip_blocks + n_blocks) * context
    ids = ids[:need]
    blocks = [ids[i:i + context] for i in range(skip_blocks * context, len(ids) - context + 1, context)]
    return torch.tensor(blocks[:n_blocks])
