# Visual Mechanistic Interpretability

A static, interactive companion website for the Learning Mechanistic Interpretability series, written for people who can code a little but know no ML.

Live site (GitHub Pages): <https://adamstebbing.github.io/mechanistic-interpretability/>

## Chapters

| Chapter | Topic | Data source |
|---|---|---|
| 0. The Math Behind It | Vectors, dot products, softmax, and high dimensions | Interactive simulations + `mi-00-optional-ml-math-intro` |
| 1. How a Circuit Forms | Induction heads in tiny attention-only transformers | `data/ch1_induction.json` (from `mi-01-induction-heads`) |
| 2. Tracing a Circuit in GPT-2 | Direct logit attribution, activation patching, and the 18-head IOI circuit | `data/ch2_circuits.json` (from `mi-02-gpt2-circuits`) |
| 3. Breaking a Model into Features | Superposition, sparse autoencoders, steering, and SAE limits | `data/ch3_features.json` (from `mi-03-sparse-features`) |
| 4. Reading Unspoken Thoughts | Logit lens, probes, refusal direction, Jacobian lens, and concept swaps | `data/ch4_thoughts.json` (from `mi-04-reading-thoughts`) |
| 5. Does a Small Model Have a Workspace? | Global workspace tests on Qwen2.5-0.5B and 1.5B, honest limits | `data/ch5_workspace.json` (from `mi-05-small-workspace`) |

## Run locally

Because the chapters load their JSON datasets with `fetch()`, serve the folder over HTTP rather than opening `index.html` via `file://`:

```powershell
cd visual-mech-interp
python -m http.server 8000
```

Then open `http://localhost:8000` in your browser.

## Deployment

`.github/workflows/pages.yml` deploys `visual-mech-interp/` directly to GitHub Pages on pushes to `main` (no build step or Node dependencies required). In your GitHub repository settings under **Settings -> Pages**, set **Source** to **GitHub Actions**.

## Who did what

The site code and visual explainers were built with an agent from the experiments and notebooks in projects `mi-00` through `mi-05`.

MIT license.
