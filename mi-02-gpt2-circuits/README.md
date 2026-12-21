# Tracing a circuit in GPT-2

How does GPT-2 small finish "When Mary and John went to the store, John gave a drink to ___" with "Mary"?

This project finds the attention heads that do it, tests which ones *cause* the answer, and checks whether a small group of them is enough on its own. It follows [project 1](../mi-01-induction-heads), and uses the same teaching style.

It is the second in a series of projects in which I'm learning mechanistic interpretability.

## The short version

The task is called indirect object identification. The model has to notice which name is repeated, then output the *other* one. We use the logit difference between the right name and the repeated name as the measurement.

| Tool | Question it answers | What we found |
|---|---|---|
| Direct logit attribution | Who writes the answer? | A few late heads (9.9, 9.6, 10.0) write it, and two (10.7, 11.10) push back |
| Activation patching | Who causes it? | The information starts at the name positions and moves to the last token around layers 8 to 10. No single head is decisive |
| Attribution patching | Can we find them faster? | About 40 times faster, and close for heads, but badly wrong for early residual-stream patches |
| Circuit test | Is a small group enough? | 18 of 144 heads reproduce the full logit difference between the two names, but not the model's top guess |

The S-inhibition heads (7.3, 7.9, 8.6, 8.10) matter most. Removing them roughly halves the attention that name movers 9.9 and 9.6 pay to the right name.

The circuit's group names come from Wang et al. (2022). The notebooks treat them as hypotheses and test them.

## Work through it

| Notebook | What it covers |
|---|---|
| [1. Meet GPT-2 small](notebooks/01_meet_gpt2.ipynb) | Tokens, LayerNorm, MLPs, the task and the logit difference |
| [2. Logit attribution](notebooks/02_logit_attribution.ipynb) | Who writes the answer directly |
| [3. Activation patching](notebooks/03_activation_patching.ipynb) | Who causes it: sufficient versus necessary |
| [4. Attribution patching](notebooks/04_attribution_patching.ipynb) | A fast estimate, and where it fails |
| [5. Assembling the circuit](notebooks/05_assembling_the_circuit.ipynb) | Testing whether 18 heads are enough |
| [6. Your experiments](notebooks/06_your_experiments.ipynb) | Open questions |

Each notebook asks for a guess before key results (**Predict**), includes folded intuition and math notes, and ends sections with quick questions that give feedback (**Check yourself**). The notebooks start without outputs so you can predict each result before seeing it. **To see the results without running anything, use [`notebooks/executed/`](notebooks/executed).** There the quizzes appear as plain text, with answers folded away.

## Run it

You need Python 3.10 or newer. The first run downloads GPT-2 small (about 500 MB). A GPU is optional: everything here runs on a CPU, though the patching cells take a minute or two each.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -e ".[dev]"
jupyter lab
```

The third line is for NVIDIA GPUs. Skip it to get the default build for your system. On macOS or Linux, activate with `source .venv/bin/activate`.

- `python -m pytest` runs the tests and every notebook top to bottom (this takes a while).
- Uses [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) 3 through `TransformerBridge`, not the deprecated `HookedTransformer`.

## What's inside

```
src/circuits/    prompts, model loading, attribution, patching and chart code
notebooks/       the guided walkthrough
JOURNAL.md       your predictions and experiments
```

## Limits

This explains one behavior in one model, on four templates with two names. The circuit is shown to be *sufficient for choosing between the two names* on these prompts. It is not shown to be necessary (backups cover for removed heads), and with the other heads averaged out the model almost never ranks the right name first overall. We keep every MLP in the circuit test and do not study them. The head groups are named after Wang et al. (2022), and our evidence supports their roles only in part.

## Who did what

The code and notebooks were written by an agent. `JOURNAL.md` is for you to write your predictions, experiments, and conclusions.

Some of the wording can certainly be improved but I've found it's good enough for teaching myself. If you have any suggestions, feel free to open a Pull Request. All contributions are appreciated!

## Background

- Wang et al., [Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small](https://arxiv.org/abs/2211.00593) (2022)
- Nanda, [Attribution Patching: Activation Patching at Industrial Scale](https://www.neelnanda.io/mechanistic-interpretability/attribution-patching) (2023)
- Syed et al., [Attribution Patching Outperforms Automated Circuit Discovery](https://arxiv.org/abs/2310.10348) (2023)
- Conmy et al., [Towards Automated Circuit Discovery for Mechanistic Interpretability](https://arxiv.org/abs/2304.14997) (2023) - background on automated circuit search

MIT license.
