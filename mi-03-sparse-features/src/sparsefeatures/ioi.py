"""The indirect-object task from project 2, rebuilt here so this project does not need TransformerLens.

    <|endoftext|> When Mary and John went to the store , John gave a drink to   ->  Mary

Every prompt has the same length, so position numbers mean the same thing in all of them.
"""

import torch

from . import gpt

NAMES = ["Mary", "John", "Tom", "James", "Dan", "Sarah", "Amy", "Alex", "Emma", "Anna",
         "David", "Chris", "Kate", "Paul", "Mark", "Lisa", "Mike", "Jack", "Ben", "Sam"]
PLACES = ["store", "park", "office", "school", "garden", "market", "beach", "station"]
OBJECTS = ["drink", "book", "letter", "ring", "ball", "gift", "bone", "snack"]
OPENERS = ["When", "After", "Once", "While"]
VERBS = ["gave", "handed", "passed", "sent"]
TEMPLATE = "{opener} {first} and {second} went to the {place}, {s} {verb} a {obj} to"
POSITION_NAMES = {2: "first name", 4: "second name", 10: "repeated name (S2)", 14: "last token (END)"}


def make_batch(tok, n=64, seed=0):
    """Returns (tokens [n, 15], io [n], s [n]): the prompt, the right name, and the repeated name."""
    g = torch.Generator().manual_seed(seed)

    def pick(options):
        return options[int(torch.randint(len(options), (1,), generator=g))]

    texts, io, s = [], [], []
    for _ in range(n):
        a, b = (NAMES[i] for i in torch.randperm(len(NAMES), generator=g)[:2].tolist())
        order = [a, b] if torch.rand(1, generator=g) < 0.5 else [b, a]
        texts.append(TEMPLATE.format(opener=pick(OPENERS), first=order[0], second=order[1], s=b,
                                     place=pick(PLACES), verb=pick(VERBS), obj=pick(OBJECTS)))
        io.append(tok.encode(" " + a)[0])
        s.append(tok.encode(" " + b)[0])
    ids = [[tok.eos_token_id] + tok.encode(t) for t in texts]
    assert len({len(i) for i in ids}) == 1, "prompts must be the same length"
    return torch.tensor(ids), torch.tensor(io), torch.tensor(s)


def logit_diff(logits, io, s):
    """How much more the model likes the right name than the repeated one, at the last position."""
    last = logits[:, -1]
    return (last.gather(1, io[:, None]) - last.gather(1, s[:, None])).squeeze(1)


def run(model, tokens, edit=None, layer=gpt.LAYER):
    return gpt.run_with_edit(model, tokens, edit, layer) if edit else model(tokens).logits


@torch.no_grad()
def baseline(model, tokens, io, s):
    return logit_diff(model(tokens).logits, io, s).mean().item()


def feature_attribution(model, sae, tokens, io, s, layer=gpt.LAYER):
    """Gradient times activation for every feature at every position: [positions, n_features].

    Estimates how much the logit difference would fall if that feature were switched off there.
    The SAE's rebuild error is passed through untouched, so the model still sees all of the activation.
    """
    store = {}

    def edit(x):
        with torch.enable_grad():
            f = sae.encode(x).detach().requires_grad_(True)
            store["f"] = f
            rebuilt = sae.decode(f)
            return rebuilt + (x - rebuilt).detach()   # rebuild plus the error, so the value is exactly x

    with torch.enable_grad():
        logits = run(model, tokens, edit, layer)
        logit_diff(logits, io, s).sum().backward()
    f = store["f"]
    return (f * f.grad).mean(0).detach()


@torch.no_grad()
def ablate_features(model, sae, tokens, io, s, features, positions=None, layer=gpt.LAYER):
    """Mean logit difference after switching the chosen features off (at `positions`, default all)."""
    features = torch.as_tensor(features, device=gpt.device())

    def edit(x):
        f = sae.encode(x)
        removed = torch.zeros_like(f)
        removed[..., features] = f[..., features]
        if positions is not None:
            mask = torch.zeros(f.shape[1], device=f.device, dtype=torch.bool)
            mask[list(positions)] = True
            removed = removed * mask[None, :, None]
        return x - (removed @ sae.W_dec) / sae.input_scale

    return logit_diff(run(model, tokens, edit, layer), io, s).mean().item()
