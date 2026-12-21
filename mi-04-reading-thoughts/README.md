# Reading a model's unspoken thoughts

Can we read what a language model is thinking but not saying?

This project builds four reading tools from scratch, on GPT-2 small and one small chat model, and tests each one by changing the model and watching what happens. It is the fourth in a series of projects in which I'm learning mechanistic interpretability, and it prepares the ground for project 5.

## The short version

| Tool | What it does |
|---|---|
| Logit lens | Reads each layer's state as next-word guesses |
| Linear probe | Finds a concept (review sentiment) with a small classifier |
| Concept direction | Isolates refusal as the difference between harmful and harmless requests |
| Jacobian lens (J-lens) | Translates a state to the output basis first, then to words |

<details><summary>Spoiler: summary of what we found (open after working through the notebooks)</summary>

- **Logit lens:** Good at late layers, poor early. Shows what comes *next* rather than the concept sitting at the current token.
- **Linear probe:** Reads sentiment reliably from layer 0, while single-layer removal only matters at layers 9 to 11 (later layers rebuild it from the adjective token).
- **Concept direction:** Removing the refusal direction took held-out refusals from 100% to 0%, and adding it made the model refuse harmless requests.
- **Jacobian lens (J-lens):** Our from-scratch version matches the published GPT-2 lens (cosine 0.96 to 0.998). It beats the logit lens at keeping the current word readable in middle layers, and loses at predicting the immediate next word.
- **Concept swaps:** Swapping one country for another inside GPT-2 at the country tokens moved the answer toward the new capital for every pair tested, beating a random-direction control.

</details>

## Work through it

| Notebook | What it covers |
|---|---|
| [1. The logit lens](notebooks/01_logit_lens.ipynb) | Watching a guess form, and where it fails |
| [2. Probes](notebooks/02_probes.ipynb) | Finding a concept, and asking if it is used |
| [3. One direction](notebooks/03_one_direction.ipynb) | The refusal direction: remove it and add it back |
| [4. The Jacobian lens](notebooks/04_jacobian_lens.ipynb) | Building it, and checking it against the published one |
| [5. Swapping concepts](notebooks/05_swapping_concepts.ipynb) | Editing a concept inside the model |
| [6. Your experiments](notebooks/06_your_experiments.ipynb) | Open questions |

Each notebook asks for a guess first (**Predict**) and ends sections with quick questions (**Check yourself**). **To see results without running anything, use [`notebooks/executed/`](notebooks/executed).**

## Run it

You need Python 3.10 or newer and a GPU with about 8 GB (the chat model in notebook 3 is about 3 GB; everything else is small). First runs download models and text from Hugging Face.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -e ".[dev]"
jupyter lab
```

The third line is for NVIDIA GPUs. Skip it to get the default build for your system. On macOS or Linux, activate with `source .venv/bin/activate`.

- `python -m pytest` runs the tests and every notebook (about 15 minutes).
- `python scripts/fit_jlens.py 64` refits the J-lens (about 10 minutes on an RTX 2070 SUPER). It overwrites `results/jlens_gpt2.pt`.
- `python scripts/run_notebooks.py` regenerates `notebooks/executed/`.

## What's inside

```
src/thoughts/   model access, lenses, probes, directions, J-lens, swap
notebooks/      the guided walkthrough
results/        the J-lens fit for GPT-2 small
JOURNAL.md      your predictions and experiments
```

## Limits

- GPT-2 small is weak: it answers "Paris" only about 2% of the time, so the swap test uses log-odds.
- The refusal test uses 16 + 16 hand-written requests and a crude "starts with I'm sorry" detector.
- The probe edit removes one direction at one position and layer, so a small effect is not proof of non-use.
- One J-lens fit (64 passages) and one concept type for swapping.
- The J-lens here is a linear average of a non-linear model. Notebook 4 shows where that costs accuracy.

## Who did what

The code and notebooks were written by an agent. `JOURNAL.md` is for you to write your predictions, experiments, and conclusions.

## Background

- Arditi et al., [Refusal in Language Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717) (2024)
- Gurnee et al., [Verbalizable Representations Form a Global Workspace in Language Models](https://transformer-circuits.pub/2026/workspace/index.html) (2026), and the authors' [code](https://github.com/anthropics/jacobian-lens)
- Published lenses: [neuronpedia/jacobian-lens](https://huggingface.co/neuronpedia/jacobian-lens)

MIT license.
