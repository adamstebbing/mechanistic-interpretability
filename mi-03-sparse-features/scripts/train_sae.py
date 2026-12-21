"""Train the SAE on GPT-2 small, layer 8. Run from the project folder:

    python scripts/train_sae.py [tokens] [l1] [expansion] [steps]

Runs GPT-2 over wikitext once, caches the layer 8 activations, then trains on random batches.
Saves models/sae_gpt2_L8.pt and results/sae_history.json.
"""

import json
import sys
import time
from pathlib import Path

import torch

from sparsefeatures import gpt
from sparsefeatures.sae import SparseAutoencoder, evaluate, save_sae, train_sae

ROOT = Path(__file__).resolve().parents[1]
N_TOKENS = int(float(sys.argv[1])) if len(sys.argv) > 1 else 4_000_000
L1 = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
EXPANSION = int(sys.argv[3]) if len(sys.argv) > 3 else 8
BATCH = 4096
STEPS = int(sys.argv[4]) if len(sys.argv) > 4 else 12000

if __name__ == "__main__":
    dev = gpt.device()
    model, tok = gpt.load_gpt2()
    sae = SparseAutoencoder(gpt.D_MODEL, gpt.D_MODEL * EXPANSION).to(dev)

    start = time.time()
    tokens = gpt.text_batches(tok, N_TOKENS)

    def activations(chunk):
        x, _ = gpt.get_acts(model, chunk.to(dev))
        return x[:, 1:].reshape(-1, gpt.D_MODEL)   # position 0 behaves oddly, so leave it out

    # Stage 1: run GPT-2 once and keep the activations (half precision, in CPU memory).
    cache = ROOT / "data" / f"gpt2_L8_acts_{N_TOKENS}.pt"
    if cache.exists():
        pool = torch.load(cache)
    else:
        pool = torch.cat([activations(tokens[i:i + 128]).half().cpu() for i in range(0, len(tokens), 128)])
        cache.parent.mkdir(exist_ok=True)
        torch.save(pool, cache)
    print(f"{len(pool):,} activations cached in {time.time() - start:.0f}s", flush=True)

    with torch.no_grad():
        sample = pool[:50_000].to(dev).float()
        sae.input_scale.fill_((gpt.D_MODEL ** 0.5) / sample.norm(dim=-1).mean())
        sae.b_dec.data = (sample * sae.input_scale).median(0).values

    # Stage 2: train on random batches from the pool (several passes over it).
    def batches():
        g = torch.Generator().manual_seed(0)
        for _ in range(STEPS):
            yield pool[torch.randint(len(pool), (BATCH,), generator=g)].to(dev).float()

    history = train_sae(sae, batches(), l1=L1, total=STEPS, log_every=STEPS // 20)
    sae.eval()
    held_out = gpt.text_batches(tok, 200_000, skip_tokens=50_000_000)
    with torch.no_grad():
        test = activations(held_out[:256])
        history["final"] = evaluate(sae, test)
        history["loss"] = gpt.loss_recovered(model, held_out[:64].to(dev), sae)
    history["config"] = {"tokens": N_TOKENS, "l1": L1, "expansion": EXPANSION}
    print(history["final"], history["loss"])
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)
    save_sae(sae, ROOT / "models" / "sae_gpt2_L8.pt")
    (ROOT / "results" / "sae_history.json").write_text(json.dumps(history))
    print(f"done in {time.time() - start:.0f}s")
