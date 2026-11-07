"""The made-up language our models learn.

Each sequence is a random "phrase" repeated until the context is full:

    phrase:    q f m a ...            (length P, different for every sequence)
    sequence:  q f m a ... q f m a ... q f m a ...

There are two separate things to learn:

1. BIGRAMS. Phrases are not uniformly random. Every token has favourite
   successors, so the current token alone gives a hint about the next one.
2. REPETITION. After the first copy, the next token is (almost) certain, but
   only for a model that can look back and find what came next last time.

P varies, so "always look back 20 positions" does not work. The model has to
match on content, which is what an induction head does.
"""

import torch


class RepeatedPhrases:
    def __init__(self, n_vocab=64, n_ctx=64, min_period=10, max_period=30,
                 n_favourites=4, p_favourite=0.5, language_seed=0):
        self.n_vocab, self.n_ctx = n_vocab, n_ctx
        self.min_period, self.max_period = min_period, max_period
        # The "grammar" is fixed by language_seed, so all models learn the same one.
        g = torch.Generator().manual_seed(language_seed)
        favourites = torch.rand(n_vocab, n_vocab, generator=g).topk(n_favourites, dim=-1).indices
        probs = torch.full((n_vocab, n_vocab), (1 - p_favourite) / n_vocab)
        probs.scatter_add_(1, favourites, torch.full(favourites.shape, p_favourite / n_favourites))
        self.bigram_probs = probs  # [V,V]: row = current token, column = next token

    def sample(self, batch, generator=None, period=None, device="cpu"):
        """Return (tokens [B,T], periods [B]). Pass `period` to fix the phrase length."""
        g = generator
        if period is None:
            periods = torch.randint(self.min_period, self.max_period + 1, (batch,), generator=g)
        else:
            periods = torch.full((batch,), period)
        longest = int(periods.max())
        phrase = torch.empty(batch, longest, dtype=torch.long)
        phrase[:, 0] = torch.randint(self.n_vocab, (batch,), generator=g)
        for t in range(1, longest):
            phrase[:, t] = torch.multinomial(self.bigram_probs[phrase[:, t - 1]], 1, generator=g)[:, 0]
        index = torch.arange(self.n_ctx)[None] % periods[:, None]
        return phrase.gather(1, index).to(device), periods.to(device)

    def bigram_entropy(self):
        """Best possible loss from knowing only the current token (in nats)."""
        p = self.bigram_probs
        # Long-run frequency of each token, found by repeatedly applying the grammar.
        freq = torch.full((self.n_vocab,), 1 / self.n_vocab)
        for _ in range(200):
            freq = freq @ p
        return float(-(freq[:, None] * p * p.log()).sum())


def prediction_masks(tokens, periods):
    """Split predictions into (first copy, repeated part). Both are [B, T-1].

    Entry t is about predicting token t+1 from tokens 0..t. The target first
    repeats when t+1 == P. At that point the model has only seen token P-1 once,
    with nothing after it, so it cannot yet know. Predictions from t == P onwards
    are the ones that looking back can solve.
    """
    t = torch.arange(tokens.shape[1] - 1, device=tokens.device)[None]
    return t < periods[:, None] - 1, t >= periods[:, None]


ALPHABET = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+/"


def to_text(tokens):
    """Show a sequence of token numbers as characters, one per token."""
    return "".join(ALPHABET[int(t)] for t in tokens)
