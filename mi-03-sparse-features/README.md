# Breaking a model into features

What are the units of meaning inside a language model?

Single neurons are a poor answer: each fires for a jumble of unrelated things. This project shows why (superposition), trains **sparse autoencoders** that pull the jumble apart into directions that are easier to read, and then reads, tests and pushes on those directions in GPT-2 small.

It is the third in a series of projects in which I'm learning mechanistic interpretability.

## Work through it

| Notebook | What it covers |
|---|---|
| [1. Superposition](notebooks/01_superposition.ipynb) | A toy model that stores 5 ideas in 2 dimensions |
| [2. A sparse autoencoder on the toy](notebooks/02_sparse_autoencoder_toy.ipynb) | Recovering hidden features when we have an answer key |
| [3. An SAE on GPT-2](notebooks/03_sae_on_gpt2.ipynb) | Training one on a real model, and comparing it with a published one |
| [4. Reading features](notebooks/04_reading_features.ipynb) | Labeling a feature, then testing the label on text you haven't seen |
| [5. Pushing features, and the limits](notebooks/05_steering_and_limits.ipynb) | Steering the model, and what an SAE fails to capture |
| [6. The circuit, in features](notebooks/06_the_circuit_in_features.ipynb) | Project 2's name-picking circuit, described in features instead of heads |

Each notebook pairs hands-on code and charts with **Predict** prompts before key results, folded intuition notes, and **Check yourself** questions with feedback. The notebooks start without outputs so you can predict each result before seeing it. **To see the results without running anything, use [`notebooks/executed/`](notebooks/executed).** There the sliders and quizzes appear as plain text, with answers folded away.

The math is covered by the optional [lesson 0](../mi-00-optional-ml-math-review) (especially [notebook 8](../mi-00-optional-ml-math-review/notebooks/08_rank_superposition_and_pytorch.ipynb) on rank and superposition). Notebook 1 of project 1 is a good warm-up for vectors in a residual stream.

## Run it

You need Python 3.10 or newer. A GPU is strongly recommended for notebooks 3 to 6 (the trained SAE is included, so you do not have to train one).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -e ".[dev]"
jupyter lab
```

The third line is for NVIDIA GPUs. Skip it to get the default build for your system. On macOS or Linux, activate with `source .venv/bin/activate`.

- The first run downloads GPT-2 small (about 500 MB), the published SAE (about 150 MB) and the wikitext-103 text (about 150 MB), and caches them.
- `python -m pytest` runs the tests and every notebook top to bottom.
- `python scripts/train_sae.py` retrains the SAE. It overwrites the included one, and exact numbers vary between machines.

## What's inside

```
src/sparsefeatures/   toy model, SAE, GPT-2 helpers, the name-picking task, analysis and chart code
notebooks/            the guided walkthrough
models/               the trained SAE
results/              its training record
JOURNAL.md            your predictions and experiments
```

## Limits

The SAE here is small and was trained for minutes, not days, so its features are rougher than the published ones. Whether features found this way are the model's own units, or one of many ways to carve up the same space, is an open question; notebook 5 shows some of the evidence against taking them too literally.

The circuit analysis in notebook 6 reads one layer through one SAE. It shows that a few features carry the task's information there, not that they are the circuit.

## Who did what

The code and notebooks were written by an agent. `JOURNAL.md` is for you to write your predictions, experiments, and conclusions.

## Background

- Elhage et al., [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html) (2022)
- Templeton et al., [Scaling Monosemanticity](https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html) (2024)
- Bloom, [GPT2-Small-SAEs-Reformatted](https://huggingface.co/jbloom/GPT2-Small-SAEs-Reformatted) (the published SAE we compare against)
- Rajamanoharan et al., [Improving Dictionary Learning with Gated Sparse Autoencoders](https://arxiv.org/abs/2404.16014) (2024)
- Wang et al., [Interpretability in the Wild](https://arxiv.org/abs/2211.00593) (2022), the circuit used in notebook 6
- Gurnee et al., [Finding Neurons in a Haystack](https://arxiv.org/abs/2305.01610) (2023)
- Marks et al., [Sparse Feature Circuits](https://arxiv.org/abs/2403.19647) (2024)

MIT license.
