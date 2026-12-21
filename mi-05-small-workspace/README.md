# Does a small model have a workspace?

The workspace paper (Gurnee et al., 2026) argues that large language models hold a small set of concepts they could put into words, even when they have not, and reason with them. This project reruns its key tests on two small models of one family, Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct, using the tools built in project 4. It is the fifth in a series of projects in which I'm learning mechanistic interpretability.

## The short version

| Test | What it asks | What we found (0.5B / 1.5B) |
|---|---|---|
| Method check | Do the tools work on these models? | The swap works on easy cases (58% of trials, 80 to 90% for countries). The lens as a *reader* is weak: the hidden word is in its top 10 for about a third of prompts, mostly in late layers, and it is not clearly better than the logit lens |
| Report | Does swapping a concept change what the model says it is thinking of? | Yes: 68% / 57% of swaps, against 7% / 9% for a random direction |
| Reasoning | Does swapping a hidden middle step change the answer? | Yes: 40% / 45% of two-hop facts flip, against 7% / 4% for random and 0% / 4% for a wrong concept |
| Selectivity | Is it used for flexible tasks but not automatic ones? | Inconclusive. Explicit questions show more language words than automatic ones, but not the *right* language, and the models mostly fail the task |
| Ablation | Does removing it hurt reasoning more than simple tasks? | Removing a subspace: not shown, since random removal does the same. Removing the *one concept direction*: hidden-step facts are still answered 0% / 45% of the time (random direction: 90% / 99%) |
| Sizes | Does it grow with size? | No difference we can detect between 0.5B and 1.5B |

**Verdict.** The part of the picture about concept directions that can be written, read and are needed holds up in both models. The part about selective, limited-capacity use could not be tested fairly. This is not "small models do not show this", and it is not "they do". Nothing here bears on whether models have experiences, and neither does the paper.

## Work through it

| Notebook | What it covers |
|---|---|
| [1. Check the method first](notebooks/01_check_the_method.ipynb) | Does the lens find hidden concepts? Does a swap work where it should? |
| [2. Report](notebooks/02_report.ipynb) | Swapping the concept a model is "thinking of" |
| [3. Reasoning](notebooks/03_reasoning.ipynb) | Swapping a hidden middle step in two-hop facts |
| [4. Selectivity](notebooks/04_selectivity.ipynb) | Is the space used for flexible tasks but not automatic ones? |
| [5. Ablation](notebooks/05_ablation.ipynb) | Taking the workspace away |
| [6. Sizes and the workspace idea](notebooks/06_sizes_and_the_workspace_idea.ipynb) | Side-by-side results, the theory, and a claim-by-claim verdict |
| [7. Your experiments](notebooks/07_your_experiments.ipynb) | Open questions |

Each notebook asks for a guess first (**Predict**) and ends sections with quick questions (**Check yourself**). **To see results without running anything, use [`notebooks/executed/`](notebooks/executed).**

## Run it

You need Python 3.10 or newer and a GPU with about 8 GB. The 1.5B model is about 3 GB in half precision. First runs download the models, WikiText and the published lens from Hugging Face.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -e ".[dev]"
jupyter lab
```

The third line is for NVIDIA GPUs. Skip it to get the default build for your system. On macOS or Linux, activate with `source .venv/bin/activate`.

- `python -m pytest` runs the tests and every notebook (about 40 minutes).
- `python scripts/fit_jlens.py 64` refits the 0.5B lens (about 20 minutes on an RTX 2070 SUPER). It overwrites `results/jlens_qwen05.pt`.
- `python scripts/run_notebooks.py` regenerates `notebooks/executed/` and `results/*.json`. Pass notebook numbers (`03 05`) to run only those.

## What's inside

```
src/workspace/   model access, lens, edits (swap, ablate), the five experiments
notebooks/       the guided walkthrough
prompts/         the authors' prompt sets (Apache-2.0, see the license file there)
results/         the 0.5B lens, and each notebook's headline numbers (read by notebook 6)
JOURNAL.md       your predictions and experiments
```

## Limits

- Two sizes of one family, a factor of three apart. "No size difference" means none we could detect.
- Small samples: 30 to 57 trials for the swaps, 12 prompts for the stated-concept ablation, 20 passages for selectivity.
- The 0.5B lens is one fit of 64 passages; the 1.5B lens is the authors' fit of the same recipe.
- Design choices that are mine, not the paper's: the band (middle 40% of layers), leaving the first token alone (Qwen's attention sink), using a concept's first token for its direction, and the principal-directions "workspace subspace".
- The models are weak. They answer 34% and 59% of the two-hop facts without any edit. Several tests are limited by what the models can do, not by the method.
- The paper's safety audits and training method are left out.

## Who did what

The code and notebooks were written by an agent. `JOURNAL.md` is for you to write your predictions, experiments and conclusions in.

## Background

- Gurnee et al., [Verbalizable Representations Form a Global Workspace in Language Models](https://transformer-circuits.pub/2026/workspace/index.html) (2026), and the authors' [code and prompts](https://github.com/anthropics/jacobian-lens)
- Published lenses: [neuronpedia/jacobian-lens](https://huggingface.co/neuronpedia/jacobian-lens)
- Baars, *A Cognitive Theory of Consciousness* (1988), and Dehaene and Changeux, *Experimental and Theoretical Approaches to Conscious Processing* (Neuron, 2011), for the human theory
- Open Problems in Mechanistic Interpretability ([2501.16496](https://arxiv.org/abs/2501.16496))

MIT license for the code; the prompt sets in `prompts/` are the authors' and are Apache-2.0.
