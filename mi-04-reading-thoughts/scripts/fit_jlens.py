"""Fit a Jacobian lens for GPT-2 small from scratch and save it to results/jlens_gpt2.pt.

    python scripts/fit_jlens.py [n_prompts]

About 8 seconds per prompt on an RTX 2070 SUPER. The notebook uses the saved file if it exists.
"""

import sys
import time
from pathlib import Path

from thoughts import jlens
from thoughts.data import wikitext_blocks
from thoughts.lm import load

n = int(sys.argv[1]) if len(sys.argv) > 1 else 64
model, tok = load()
blocks = wikitext_blocks(tok, n)
start = time.time()


def report(k, total, _):
    if k % 10 == 0 or k == total:
        print(f"{k}/{total} prompts, {time.time() - start:.0f}s", flush=True)


J = jlens.fit(model, blocks, progress=report)
out = Path(__file__).parent.parent / "results" / "jlens_gpt2.pt"
jlens.save(J, out)
print("saved", out)
