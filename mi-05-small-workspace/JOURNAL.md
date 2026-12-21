# Journal

Write predictions **before** running the cell, and don't edit them afterwards. Rough guesses are fine.

## Predictions

### 1.1 Checking the method

- Will the J-lens find hidden words better than the logit lens in the 0.5B model?:
- 0.5B or 1.5B, which has the cleaner lens?:
- A swap of France for Italy on easy prompts will flip the answer in about this share of trials:
- What happened:

### 2.1 Report

- Share of swaps (original answer -> another word) that make the model say the new word:
- Random-direction control:
- Does the bigger model do better?:
- What happened:

### 3.1 Reasoning

- Share of two-hop facts where swapping the hidden step flips the answer:
- Will the swap to a wrong-but-real concept do the same thing?:
- Which layers matter?:
- What happened:

### 4.1 Selectivity

- Label hits for the explicit question vs the automatic one:
- What would make me doubt the result:
- What happened:

### 5.1 Ablation

- Removing a 64-dimensional workspace subspace: reasoning falls by / simple tasks fall by:
- Compared with 64 random directions:
- What happened:

### 6.1 The overall picture

- Does a small model have a workspace, on this evidence? (yes / partly / no / cannot tell):
- The evidence that would most change my answer:

## My experiments

### Experiment 1

- Question:
- Prediction:
- What I did:
- Result:
- What would have changed my mind:

### Experiment 2

- Question:
- Prediction:
- What I did:
- Result:

## My own small question

## Explain it (draft of the website chapter "Does a small model have a workspace?")

## Questions I can answer without notes

1. Why does the paper's claim need a selectivity test and an ablation, and not just a swap that works?
2. What would "small models do not show this" look like, and why does the method check in notebook 1 matter for believing it?
3. What does the global workspace theory say about human thought, and what does this project say about consciousness?
