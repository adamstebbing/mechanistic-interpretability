"""Fit a Jacobian lens for Qwen2.5-0.5B-Instruct from scratch and save it to results/jlens_qwen05.pt.

    python scripts/fit_jlens.py [n_prompts]

The larger model uses the authors' published lens (fitted the same way on 64 WikiText prompts), so only the
small model needs fitting. Runs in float32 because it needs gradients.
"""

import sys
import time
from pathlib import Path

import torch

from workspace import fit
from workspace.data import wikitext_blocks
from workspace.lm import load

n = int(sys.argv[1]) if len(sys.argv) > 1 else 64
model, tok = load("small", dtype=torch.float32)
blocks = wikitext_blocks(tok, n)
start = time.time()


def report(k, total, _):
    if k % 4 == 0 or k == total or k <= 2:
        print(f"{k}/{total} prompts, {time.time() - start:.0f}s", flush=True)


J = fit.fit(model, blocks, dim_batch=8, progress=report)
out = Path(__file__).parent.parent / "results" / "jlens_qwen05.pt"
fit.save(J, out)
print("saved", out)
