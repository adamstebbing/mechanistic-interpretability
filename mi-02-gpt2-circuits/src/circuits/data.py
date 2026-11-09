"""Indirect-object prompts, built in matched pairs.

Every prompt has the same length, so a batch needs no padding and position
numbers mean the same thing in every prompt:

    <bos> When Mary and John went to the store , John gave a drink to
      0     1    2    3   4    5    6   7    8   9   10   11  12  13   14

The right answer is the *indirect object* (IO, here Mary), the name that is
NOT repeated. The repeated name is the *subject* (S, here John). Position
names used throughout: S1 (first John), IO, S2 (second John) and END.

Each clean prompt comes with a corrupted twin where the two names swap places
everywhere, so the right answer flips from Mary to John.
"""

from dataclasses import dataclass

import torch

NAMES = ["Mary", "John", "Tom", "James", "Dan", "Sarah", "Amy", "Alex", "Emma", "Anna",
         "David", "Chris", "Kate", "Paul", "Mark", "Lisa", "Mike", "Jack", "Ben", "Sam"]
PLACES = ["store", "park", "office", "school", "garden", "market", "beach", "station"]
OBJECTS = ["drink", "book", "letter", "ring", "ball", "gift", "bone", "snack"]
OPENERS = ["When", "After", "Once", "While"]
VERBS = ["gave", "handed", "passed", "sent"]
TEMPLATE = "{opener} {first} and {second} went to the {place}, {s} {verb} a {obj} to"

FIRST_NAME, SECOND_NAME, S2_POSITION = 2, 4, 10  # position 0 is the <|endoftext|> token


@dataclass
class IOIBatch:
    """A batch of matched prompts. All tensors have one row per prompt."""
    clean_text: list
    corrupt_text: list
    clean: torch.Tensor      # [B, T] tokens; the answer is the IO name
    corrupt: torch.Tensor    # [B, T] tokens; names swapped, so the answer is the other name
    io: torch.Tensor         # [B] token of the right answer in the clean prompt
    s: torch.Tensor          # [B] token of the repeated name in the clean prompt
    positions: dict          # {"S1": i, "IO": i, "S2": i, "END": i} -> LongTensor [B]

    def __len__(self):
        return len(self.clean)


def name_token(model, name):
    ids = model.to_tokens(" " + name, prepend_bos=False)[0]
    assert len(ids) == 1, f"{name!r} is not a single token"
    return int(ids[0])


def make_batch(model, n=32, seed=0, order=None):
    """Build `n` matched prompt pairs.

    order="IO first" or "S first" fixes which name comes first in the opening clause; None mixes both.
    """
    rng = torch.Generator().manual_seed(seed)

    def pick(options):
        return options[int(torch.randint(len(options), (1,), generator=rng))]

    clean_text, corrupt_text, io, s = [], [], [], []
    S1, IO, S2 = [], [], []
    for _ in range(n):
        a, b = (NAMES[i] for i in torch.randperm(len(NAMES), generator=rng)[:2].tolist())
        io_name, s_name = a, b                       # a is the answer, b is repeated
        io_first = (torch.rand(1, generator=rng) < 0.5).item() if order is None else order == "IO first"
        order_ = [io_name, s_name] if io_first else [s_name, io_name]
        fill = dict(opener=pick(OPENERS), place=pick(PLACES), verb=pick(VERBS), obj=pick(OBJECTS))
        clean_text.append(TEMPLATE.format(first=order_[0], second=order_[1], s=s_name, **fill))
        swap = {io_name: s_name, s_name: io_name}
        corrupt_text.append(TEMPLATE.format(first=swap[order_[0]], second=swap[order_[1]], s=io_name, **fill))
        io.append(name_token(model, io_name))
        s.append(name_token(model, s_name))
        first_is_s = order_[0] == s_name
        S1.append(FIRST_NAME if first_is_s else SECOND_NAME)
        IO.append(SECOND_NAME if first_is_s else FIRST_NAME)
        S2.append(S2_POSITION)

    clean = model.to_tokens(clean_text)
    corrupt = model.to_tokens(corrupt_text)
    assert clean.shape == corrupt.shape, "prompts must be the same length"
    end = clean.shape[1] - 1
    positions = {"S1": torch.tensor(S1), "IO": torch.tensor(IO), "S2": torch.tensor(S2),
                 "END": torch.full((n,), end)}
    return IOIBatch(clean_text, corrupt_text, clean, corrupt, torch.tensor(io), torch.tensor(s), positions)
