# Learning Mechanistic Interpretability

Mechanistic interpretability is reverse engineering for neural networks: working out *how* a trained model computes its answers, not just whether they are right.

Five projects, each using ideas from the one before, plus a website that explains it all visually.

| Folder | Question it answers | Status |
|---|---|---|
| `mi-00-optional-ml-math-review` | What math does all of this lean on? (optional) | Ready to work through |
| `mi-01-induction-heads` | How does a circuit form inside a tiny model? | Ready to work through |
| `mi-02-gpt2-circuits` | Can we trace a circuit in a real model? | Ready to work through |
| `mi-03-sparse-features` | What are the units of meaning inside a model? | Ready to work through |
| `mi-04-reading-thoughts` | Can we read what a model is thinking but not saying? | Ready to work through |
| `mi-05-small-workspace` | Does a small model have a "workspace" for its thoughts? | Ready to work through |
| `visual-mech-interp` | Can I explain this to someone who knows no ML? | Starts after project 1 |

**Pace:** 5 to 8 hours a week, roughly 3 to 4 weeks per project. Project 1 may take longer, because it also covers the basics. Projects 4 and 5 add about 6 to 8 weeks.
**Papers:** "in `Papers/`" below means my local reading folder, which is not part of this repo.
**Budget:** everything is planned to run on the local GPU (RTX 2070 SUPER, 8 GB). The $100 of cloud money is a reserve.

## How each project works

An agent writes the code. You do the scientific thinking.

**If the math is unfamiliar,** start with the optional lesson 0, `mi-00-optional-ml-math-review`: eight short notebooks from school algebra up to gradient descent and PyTorch. Every notebook in the series follows the same hands-on rhythm: visual intuition, a **Predict** prompt before key results, and quick **Check yourself** questions with feedback.

The project loop:

1. **Predict.** Write what you expect before running each key result.
2. **Run and compare.** Being wrong is the useful part, so don't edit old predictions.
3. **Direct 2 or 3 experiments.** You choose the question, the comparison, and what would change your mind.
4. **Ask one small question of your own** and answer it.
5. **Explain it** by drafting the website chapter in your own words.

A project is finished when the known result is reproduced, your predictions and experiments are filled in, you can answer about 10 questions from an agent without notes, and the chapter is live.

---

## Project 1: Watch a circuit form

Train tiny attention-only transformers on a made-up language. Models with two layers learn to continue repeated patterns using *induction heads*; find those heads, break them, and read the mechanism from the weights.

**New ideas:** vectors and matrices, training, attention, the residual stream, QK and OV circuits, ablation, composition between layers.

**Read alongside**
- *A Mathematical Framework for Transformer Circuits* (in `Papers/`). Read up to the one-layer section after notebook 2, and the two-layer section after notebook 4. It is dense, so skimming is fine.
- *In-context Learning and Induction Heads* (Olsson et al., 2022). Not in `Papers/`; free at transformer-circuits.pub.

## Project 2: Trace a circuit in a real model

Find how GPT-2 small completes "When Mary and John went to the store, John gave a drink to ___".

1. Meet a real model, with the parts project 1 left out: MLPs, LayerNorm and a real tokenizer.
2. Logit attribution: which parts push toward "Mary"?
3. Activation patching: swap activations between two prompts to test what *causes* the answer.
4. Attribution patching: a fast approximation, and where it goes wrong.
5. Assemble the circuit, then test whether it is enough on its own.

**Tools:** TransformerLens 3, using `TransformerBridge` (its older `HookedTransformer` is deprecated).

**Read alongside**
- *Attribution Patching: Activation Patching at Industrial Scale* (in `Papers/`)
- *Towards Automated Circuit Discovery* (in `Papers/`)
- *Interpretability in the Wild* (Wang et al., 2022), the paper that found this circuit. Not in `Papers/`.

## Project 3: Break a model into features (outline)

1. Superposition: show a toy model storing more ideas than it has neurons.
2. Train a sparse autoencoder (SAE) on GPT-2 small and compare it with a published one.
3. Label features, and test the labels on text you haven't seen.
4. Steer the model by turning features up and down.
5. Return to project 2's circuit and describe it in features instead of heads.
6. Be honest about the limits: what does the SAE fail to capture?

**Stretch goal:** submit the SAE to Neuronpedia, using the form at docs.neuronpedia.org/upload-saes.

**Read alongside**
- *Toy Models of Superposition* (Elhage et al., 2022). Not in `Papers/`.
- *Scaling Monosemanticity* (in `Papers/`)
- *Improving Dictionary Learning with Gated Sparse Autoencoders* (`2404.16014`)
- *Finding Neurons in a Haystack* (`2305.01610`)
- *Sparse Feature Circuits* (`2403.19647`)

## Project 4: Read a model's unspoken thoughts (outline)

Projects 4 and 5 build up to one paper: *Verbalizable Representations Form a Global Workspace in Language Models* (Gurnee et al., Anthropic, 2026), called "the workspace paper" below. It argues that models hold a small set of concepts they could put into words, even when they haven't, and reason with them. Project 4 builds the tools. Project 5 tests the claims.

1. The logit lens: translate each layer's state into words, and see where that fails.
2. Probes: train a simple classifier to find a concept, then ask whether the model actually *uses* what the probe found.
3. One concept, one direction: find the direction behind refusal, then remove it and add it back.
4. The Jacobian lens (J-lens), built from scratch: measure how nudging a layer's state changes what the model says later, on average, and use that to translate the state into words. Check ours against the published GPT-2 small lens.
5. Swap one concept for another inside the model and see whether its answer follows.

**New ideas:** logit lens, linear probes, Jacobians, concept directions, coordinate swaps.

**Models:** GPT-2 small, except for step 3. GPT-2 was never trained to refuse, so that step needs a small chat model.

**Read alongside**
- *Refusal in Language Models Is Mediated by a Single Direction* (`2406.11717`)
- The workspace paper, only the parts that introduce the Jacobian lens. Not in `Papers/`; free at [transformer-circuits.pub](https://transformer-circuits.pub/2026/workspace/index.html).

## Project 5: Does a small model have a workspace? (outline)

The paper's main experiments use the authors' own closed models, and it leaves open whether small models work this way. We rerun its key tests on two or three sizes of one open model family, such as Qwen.

1. Check the method first, on cases where it should work. Otherwise a failure could just be a bug.
2. **Report:** does swapping a concept change what the model says it is thinking of?
3. **Reasoning:** does swapping a hidden middle step change the answer? In the paper, swapping "spider" for "ant" changes the number of legs from 8 to 6.
4. **Selectivity:** is the space used for flexible tasks but not automatic ones?
5. **Ablation:** does removing it hurt reasoning more than simple tasks, and more than removing random directions does?
6. Compare model sizes, then judge what the evidence supports.
7. The "global workspace" idea: what the theory says about human thought, and what the paper does and doesn't claim. It takes no position on whether models have experiences.

"Small models don't show this" is an acceptable result, as long as step 1 passed.

**New ideas:** sparse combinations of concepts, testing a broad claim, controls, replication.

**Left out:** the paper's safety audits and its new training method, which depend on the authors' own models or large-scale training.

**Models and cost:** models up to about 2B parameters should fit on the local GPU, though this is untested. A 4B model would need compression or some of the cloud reserve, which needs your approval first.

**Use**
- [The authors' code and prompts](https://github.com/anthropics/jacobian-lens). We will probably have to write the swap and ablation code ourselves.
- [Ready-made lenses](https://huggingface.co/neuronpedia/jacobian-lens) for about 40 open models.

**Read alongside**
- The workspace paper, in full this time.
- *Open Problems in Mechanistic Interpretability* (`2501.16496`)

## The website

A static site on GitHub Pages for people who can code a little but know no ML. Each project exports its results as JSON, and one chapter is built from them:

1. How a circuit forms
2. Tracing a circuit in GPT-2
3. Breaking a model into features
4. Reading a model's unspoken thoughts
5. Does a small model have a workspace? This includes a plain explanation of the paper, what we found, and what neither can show about consciousness.

Before starting, do a proper search for existing visual introductions, so this one adds something.

## Ideas for later projects

- **Features through MLPs:** *Transcoders Find Interpretable LLM Feature Circuits* (`2406.11944`)
- **Testing high-level explanations:** *Finding Alignments Between Interpretable Causal Variables and Distributed Neural Representations* (`2303.02536`)

For context at any point: *The Building Blocks of Interpretability* shows how good visual explanation can be, and *Open Problems in Mechanistic Interpretability* (`2501.16496`) is best saved until after project 3.
