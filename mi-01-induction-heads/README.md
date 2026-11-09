# Watching a circuit form

How does a language model notice that a pattern is repeating, and continue it?

This project trains transformers small enough to take apart, finds the parts that do it (called *induction heads*), breaks them to check, and reads the mechanism from the trained weights.

It is the first in a series of projects in which I'm learning mechanistic interpretability.

## The short version

The models learn a made-up language where each sequence is a random phrase, repeated. Lower loss is better: 4.16 is blind guessing, 0 is certainty.

| Attention layers | Loss on repeated text | What the model can do |
|---|---|---|
| 0 | 3.41 | Use the current token only |
| 1 | 2.05 | Know which tokens appeared and roughly where, but not what followed what |
| 2 | 0.03 | Look up what came next last time |

In the two-layer model, one head writes a note at each position saying which token came before it. Heads in the next layer search those notes for the current token, then copy what they find.

## Work through it

| Notebook | What it covers |
|---|---|
| [0. Primer](notebooks/00_primer.ipynb) | A recap of vectors, matrices, loss and training |
| [1. Inside a transformer](notebooks/01_inside_a_transformer.ipynb) | The residual stream and attention |
| [2. One layer or two?](notebooks/02_one_layer_or_two.ipynb) | What the second layer makes possible |
| [3. Finding the heads](notebooks/03_finding_the_heads.ipynb) | Attention patterns and ablation |
| [4. Reading the mechanism](notebooks/04_reading_the_mechanism.ipynb) | The circuit, from the weights and by experiment |
| [5. Your experiments](notebooks/05_your_experiments.ipynb) | Open questions |

New to the maths? The optional [lesson 0](../mi-00-optional-ml-math-review) teaches it slowly from school algebra, and the primer says which part covers what.

Each notebook shows a picture first, asks for a guess before the answer (**Predict**), and ends sections with quick questions that give feedback (**Check yourself**). The notebooks start without outputs so you can predict each result before seeing it. **To see the results without running anything, use [`notebooks/executed/`](notebooks/executed).** There the sliders and quizzes appear as plain text, with answers folded away.

## Run it

You need Python 3.10 or newer. Trained models are included, so a GPU is optional.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -e ".[dev]"
jupyter lab
```

The third line is for NVIDIA GPUs. Skip it to get the default build for your system. On macOS or Linux, activate with `source .venv/bin/activate`.

- `python -m pytest` runs the tests and every notebook top to bottom (a few minutes).
- `python scripts/train_all.py` retrains every model, which took about 7 minutes on an RTX 2070 SUPER. It overwrites the included models, and exact numbers can vary slightly between machines.

## What's inside

```
src/induction/   the model, data, training, analysis and chart code
notebooks/       the guided walkthrough
models/          five small trained models
results/         training curves
JOURNAL.md       my predictions and experiments
```

## Limits

This is a toy. The models have no MLPs or LayerNorm, the language is invented, and the task was designed to need this circuit. It shows how induction heads *can* work, not how much of a large model's behaviour they explain. One result is still unexplained: the circuit appears to use more than the current token when searching (see notebook 4).

## Who did what

The code and notebooks were written by an AI agent. `JOURNAL.md` is for you to write-in your predictions, experiments and conclusions in .

Some of the wording can certainly be improved but I've found it's good enough for teaching myself. If you have any suggestions, feel free to open a Pull Request. All contributions are appreciated!

## Background

- Elhage et al., [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html) (2021)
- Olsson et al., [In-context Learning and Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) (2022)

MIT licence.
