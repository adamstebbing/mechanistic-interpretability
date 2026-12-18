"""Training loop. Records how the heads change as the model learns."""

import torch

from .analysis import cross_entropy, head_scores, split_loss
from .data import RepeatedPhrases
from .model import AttentionOnlyTransformer, Config


def pick_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def train(n_layers, steps=4000, batch=256, lr=1e-3, seed=0, log_every=25,
          data=None, device=None, verbose=True, **config):
    """Train one model. Returns (model, history).

    history is a list of dicts, one per checkpoint, with the loss on each part
    of the sequence and every head's previous-token and induction score.
    """
    device = device or pick_device()
    data = data or RepeatedPhrases()
    torch.manual_seed(seed)
    cfg = Config(n_layers=n_layers, n_vocab=data.n_vocab, n_ctx=data.n_ctx, **config)
    model = AttentionOnlyTransformer(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    warmup = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100))

    train_rng = torch.Generator().manual_seed(1000 + seed)
    # A separate seed, so we always measure on sequences the model never trained on.
    test_tokens, test_periods = data.sample(
        512, torch.Generator().manual_seed(999_999), device=device)

    history = []
    for step in range(steps + 1):
        if step % log_every == 0:
            with torch.no_grad():
                first, repeat = split_loss(model(test_tokens), test_tokens, test_periods)
            row = {"step": step, "loss_first": first, "loss_repeat": repeat}
            if n_layers:
                prev, ind = head_scores(model, test_tokens, test_periods)
                row |= {"prev": prev.tolist(), "induction": ind.tolist()}
            history.append(row)
            if verbose and step % (log_every * 40) == 0:
                print(f"{n_layers}-layer seed {seed} step {step:5d}  "
                      f"first copy {first:.3f}  repeated part {repeat:.3f}")
        tokens, _ = data.sample(batch, train_rng, device=device)
        loss = cross_entropy(model(tokens), tokens)
        opt.zero_grad()
        loss.backward()
        opt.step()
        warmup.step()
    return model.eval(), history
