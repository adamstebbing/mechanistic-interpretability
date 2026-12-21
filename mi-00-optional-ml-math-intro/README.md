# Lesson 0 (optional): the math behind machine learning

A gentle, visual review of the math that machine learning and mechanistic interpretability lean on. It starts from school algebra and basic Python - no calculus, linear algebra, or PyTorch required.

If the other projects ever feel like they assume too much, this is the place to come back to. If you already know a topic, skip it.

## How each notebook teaches

1. **See it first.** A picture or a slider comes before the formula.
2. **Predict, then reveal.** A **Predict** box asks for your guess. Type anything and **Reveal** unlocks.
3. **Check yourself.** Quick questions with feedback. A wrong answer gets a hint and a second try.
4. **Recap.** Each notebook ends with a short list of what to take away.

## Work through it

About 15 to 30 minutes each. Each notebook builds on the ones before it.

| Notebook | What it covers | Used later for |
|---|---|---|
| [1. Functions, models and notation](notebooks/01_functions_models_and_notation.ipynb) | Functions, parameters, loss, chaining, a symbol cheat sheet | A model is a function with knobs |
| [2. Vectors](notebooks/02_vectors.ipynb) | Lists, arrows, recipes, length | How a model stores what it knows |
| [3. Dot products and directions](notebooks/03_dot_products_and_directions.ipynb) | Overlap, cosine, projection, high dimensions | Attention scores, features |
| [4. Matrices](notebooks/04_matrices.ipynb) | Shapes, banks of dot products, warps, rank | Every weight in a transformer |
| [5. Probability and softmax](notebooks/05_probability_and_softmax.ipynb) | Distributions, softmax, temperature | Predictions, attention weights |
| [6. Logs and cross-entropy](notebooks/06_logs_and_cross_entropy.ipynb) | Logs, surprise, loss, entropy | The loss curves |
| [7. Derivatives and gradient descent](notebooks/07_derivatives_and_gradient_descent.ipynb) | Slopes, chain rule, gradients, learning rate | How training works |
| [8. Rank, superposition and PyTorch](notebooks/08_rank_superposition_and_pytorch.ipynb) | Basis, SVD, superposition, tensors and `backward()` | Reading circuits, later projects |

The notebooks start without outputs. **To read them without running anything, use [`notebooks/executed/`](notebooks/executed).** There the interactive parts appear as plain text, with answers folded away.

## Run it

You need Python 3.10 or newer.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
jupyter lab
```

On macOS or Linux, activate with `source .venv/bin/activate`. The sliders, prediction boxes and quizzes need a notebook front end that supports widgets, such as JupyterLab.

- `python -m pytest` checks the helper code and runs every notebook top to bottom.
- `MATHREVIEW_STATIC=1` switches the widgets to plain text. It is how the `executed/` copies are made.

## What's inside

```
src/mathreview/   chart, quiz and prediction helpers
notebooks/        the eight lessons
tests/            checks on the math, grading, and notebooks
```

## Who did what

The code and notebooks were written by an agent.

Then on to [project 1](../mi-01-induction-heads).

MIT license.
