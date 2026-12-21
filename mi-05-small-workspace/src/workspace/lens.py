"""Loading lenses and reading a residual vector through one.

A lens is a stack of matrices J of shape [n_layers - 1, d, d]. Reading a layer-l state h:

    lens_l(h) = unembed(J_l @ h)          (J = identity everywhere gives the plain logit lens)
"""

from pathlib import Path

import torch

from .lm import device, n_layers, unembed

RESULTS = Path(__file__).resolve().parent.parent.parent / "results"
PUBLISHED = {"large": "qwen2.5-1.5b-it/jlens/Salesforce-wikitext/Qwen2.5-1.5B-Instruct_jacobian_lens.pt"}
OWN = {"small": RESULTS / "jlens_qwen05.pt"}


def _stack(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    jd = ckpt["J"]
    return torch.stack([jd[l].float() for l in sorted(jd)])


def load_lens(key):
    """The lens for a model size key: the authors' published one if there is one, else the one we fitted."""
    if key in PUBLISHED:
        from huggingface_hub import hf_hub_download
        return _stack(hf_hub_download("neuronpedia/jacobian-lens", PUBLISHED[key])).to(device())
    if OWN[key].exists():
        return _stack(OWN[key]).to(device())
    raise FileNotFoundError(f"No lens for '{key}'. Run `python scripts/fit_jlens.py` first.")


def identity_lens(model):
    d = model.config.hidden_size
    return torch.eye(d, device=device()).expand(n_layers(model) - 1, d, d)


def read(model, J, layer, h):
    """Vocabulary logits (float32) from residual vectors h [..., d] at `layer` through lens J."""
    h = h.float()
    if layer < len(J):
        h = h @ J[layer].T
    return unembed(model, h.to(model.dtype)).float()
