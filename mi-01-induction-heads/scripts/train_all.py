"""Train every model the notebooks use. Run from the repo root:

    python scripts/train_all.py

Saves weights to models/ and training curves to results/history.json.
"""

import json
import time
from pathlib import Path

from induction.model import save_model
from induction.train import train

ROOT = Path(__file__).resolve().parents[1]
RUNS = [(0, 0), (1, 0), (2, 0), (2, 1), (2, 2)]  # (layers, seed)

if __name__ == "__main__":
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)
    histories = {}
    for n_layers, seed in RUNS:
        start = time.time()
        model, history = train(n_layers, seed=seed)
        name = f"layers{n_layers}_seed{seed}"
        save_model(model, ROOT / "models" / f"{name}.pt")
        histories[name] = history
        print(f"{name} took {time.time() - start:.0f}s")
    with open(ROOT / "results" / "history.json", "w") as f:
        json.dump(histories, f)
