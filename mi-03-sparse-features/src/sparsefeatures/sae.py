"""A sparse autoencoder: rewrite activations as a sparse sum of learned directions.

    f = relu(W_enc (x - b_dec) + b_enc)       the feature activations (mostly zero)
    x_hat = W_dec f + b_dec                   the reconstruction

Training minimises  mean squared error + l1 * sum(f * |decoder column norm|),  so
the model is pushed to explain x with as few active features as possible.
"""

import torch
from torch import nn


class SparseAutoencoder(nn.Module):
    def __init__(self, d_model, n_features, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        dec = torch.randn(n_features, d_model, generator=g)
        dec = dec / dec.norm(dim=1, keepdim=True)
        self.W_dec = nn.Parameter(dec)                 # one row per feature
        self.W_enc = nn.Parameter(dec.T.clone())       # starts as the transpose
        self.b_enc = nn.Parameter(torch.zeros(n_features))
        self.b_dec = nn.Parameter(torch.zeros(d_model))
        # Activations are multiplied by this on the way in and divided on the way out, so the
        # SAE takes and returns raw activations while training in a convenient unit size.
        self.register_buffer("input_scale", torch.ones(()))

    def encode(self, x):
        return torch.relu((x * self.input_scale - self.b_dec) @ self.W_enc + self.b_enc)

    def decode(self, f):
        return (f @ self.W_dec + self.b_dec) / self.input_scale

    def forward(self, x):
        f = self.encode(x)
        return self.decode(f), f

    @torch.no_grad()
    def normalise_decoder(self):
        self.W_dec.data /= self.W_dec.data.norm(dim=1, keepdim=True).clamp_min(1e-8)


def sae_loss(sae, x, l1):
    x_hat, f = sae(x)
    mse = (((x - x_hat) * sae.input_scale) ** 2).sum(-1).mean()
    sparsity = f.sum(-1).mean()  # decoder rows have norm 1, so this is the L1 of the scaled features
    return mse + l1 * sparsity, mse, sparsity


def train_sae(sae, batches, l1, total=None, lr=4e-4, warmup=0.05, log_every=0):
    """Train on an iterable of activation batches (each batch: [n, d_model]). Returns a history dict.

    `total` is the number of batches, needed only if `batches` is a generator.
    """
    opt = torch.optim.Adam(sae.parameters(), lr=lr, betas=(0.9, 0.999))
    total = total or len(batches)
    history = {"mse": [], "l0": []}
    for step, x in enumerate(batches):
        scale = min(1.0, (step + 1) / max(1, warmup * total))   # ramp up the l1 penalty to avoid killing features early
        loss, mse, _ = sae_loss(sae, x, l1 * scale)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sae.normalise_decoder()
        if step % max(1, total // 200) == 0:
            with torch.no_grad():
                history["mse"].append(mse.item())
                history["l0"].append((sae.encode(x) > 0).float().sum(-1).mean().item())
        if log_every and step % log_every == 0:
            print(f"step {step}: mse {mse.item():.4f}  l0 {history['l0'][-1]:.1f}")
    return history


@torch.no_grad()
def evaluate(sae, x):
    """Reconstruction quality and sparsity on a batch of activations."""
    x_hat, f = sae(x)
    err = ((x - x_hat) ** 2).sum(-1)
    var = ((x - x.mean(0)) ** 2).sum(-1)
    return {
        "l0": (f > 0).float().sum(-1).mean().item(),
        "mse": err.mean().item(),
        "explained_variance": 1 - err.sum().item() / var.sum().item(),
        "dead_fraction": ((f > 0).sum(0) == 0).float().mean().item(),
    }


def save_sae(sae, path):
    torch.save({"state": sae.state_dict(), "d_model": sae.W_dec.shape[1], "n_features": sae.W_dec.shape[0]}, path)


def load_sae(path, device="cpu"):
    blob = torch.load(path, map_location=device)
    sae = SparseAutoencoder(blob["d_model"], blob["n_features"])
    sae.load_state_dict(blob["state"])
    return sae.to(device).eval()


def load_published(layer=8, device="cpu"):
    """Joseph Bloom's GPT-2 small residual-stream SAE (24,576 features), in our SAE class.

    Downloads about 150 MB the first time. It has the same form as ours, so the same code can use it.
    """
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    path = hf_hub_download("jbloom/GPT2-Small-SAEs-Reformatted", f"blocks.{layer}.hook_resid_pre/sae_weights.safetensors")
    w = load_file(path)
    d_model, n_features = w["W_enc"].shape
    sae = SparseAutoencoder(d_model, n_features)
    sae.W_enc.data, sae.W_dec.data = w["W_enc"], w["W_dec"]
    sae.b_enc.data, sae.b_dec.data = w["b_enc"], w["b_dec"]
    return sae.to(device).eval()
