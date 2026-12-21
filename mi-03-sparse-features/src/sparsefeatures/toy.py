"""A toy model that stores more features than it has dimensions.

Following Elhage et al., "Toy Models of Superposition" (2022): n features, each
present with probability `density`, squeezed through m < n hidden dimensions and
read back out with the same matrix transposed, then a ReLU.
"""

import torch
from torch import nn


def sample_features(batch, n_features, density, generator=None, device="cpu"):
    """Each feature is on with probability `density`, and then has a value in [0, 1]."""
    values = torch.rand(batch, n_features, generator=generator, device=device)
    on = torch.rand(batch, n_features, generator=generator, device=device) < density
    return values * on


class ToyModel(nn.Module):
    def __init__(self, n_features=5, n_hidden=2, importance_decay=0.9):
        super().__init__()
        self.W = nn.Parameter(torch.randn(n_hidden, n_features) * 0.3)
        self.b = nn.Parameter(torch.zeros(n_features))
        # earlier features matter more, so the model has to choose which to keep
        self.register_buffer("importance", importance_decay ** torch.arange(n_features).float())

    def hidden(self, x):
        return x @ self.W.T

    def forward(self, x):
        return torch.relu(self.hidden(x) @ self.W + self.b)

    def loss(self, x):
        return (self.importance * (x - self(x)) ** 2).mean()


def train_toy(n_features=5, n_hidden=2, density=0.1, steps=3000, seed=0, batch=1024, lr=3e-3):
    """Train a toy model. Returns the model. Fast: a few seconds on CPU."""
    torch.manual_seed(seed)
    model = ToyModel(n_features, n_hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        loss = model.loss(sample_features(batch, n_features, density))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


@torch.no_grad()
def feature_norms(model):
    """How long each feature's direction is. About 1 means the feature is stored; about 0 means dropped."""
    return model.W.norm(dim=0)


@torch.no_grad()
def interference(model):
    """Matrix of W^T W with the diagonal removed: how much each feature leaks into the others."""
    gram = model.W.T @ model.W
    return gram - torch.diag(torch.diag(gram))


@torch.no_grad()
def count_stored(model, threshold=0.5):
    return int((feature_norms(model) > threshold).sum())


class Hidden:
    """Activations built from secret sparse features, so we can check what an SAE finds.

    `directions` is [n_true, d]: each true feature is a unit vector. A sample switches
    each feature on with probability `density` and adds up the directions of those that are on.
    """

    def __init__(self, n_true=20, d=8, density=0.05, seed=0):
        g = torch.Generator().manual_seed(seed)
        dirs = torch.randn(n_true, d, generator=g)
        self.directions = dirs / dirs.norm(dim=1, keepdim=True)
        self.n_true, self.d, self.density = n_true, d, density

    def sample(self, batch, generator=None):
        values = 0.5 + torch.rand(batch, self.n_true, generator=generator)
        on = torch.rand(batch, self.n_true, generator=generator) < self.density
        truth = values * on
        return truth @ self.directions, truth


@torch.no_grad()
def recovery(learned_directions, true_directions):
    """For each true feature, the best cosine similarity with any learned direction. 1.0 = found exactly."""
    a = learned_directions / learned_directions.norm(dim=1, keepdim=True).clamp_min(1e-8)
    return (true_directions @ a.T).max(dim=1).values
